"""Freeze the historical question texts and run the symbolic protocol once."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import stat
import sys

import student_setup
import symbolic_formalization as symbolic


ROOT = Path(__file__).resolve().parent
SUITES = (
    ("modeling_eval50", "modeling_eval50_questions.jsonl", 50),
    ("student_training_v2", "student_training_v2/heldout.json", 80),
    ("modeling_primary", "modeling_primary/heldout.json", 100),
    ("student_training_v7", "student_training_v7/protocol.json", 21),
    ("student_training_v8", "student_training_v8/protocol.json", 55),
    ("student_training_v9", "student_training_v9/protocol.json", 24),
)
GENERATION = {
    "seed": 42, "context_tokens": 4096, "max_new_tokens": 1024,
    "do_sample": False, "num_beams": 1, "truncation": False, "use_cache": True,
    "use_model_defaults": False, "chat_template": "official_tokenizer", "attention": "sdpa",
    "device_dtype": {"cpu": "float32", "cuda": "bfloat16"},
}
STATUSES = ("valid", "invalid", "abstain")
RUN_FILES = ("attempt.json", "raw.jsonl", "statements.jsonl", "summary.json")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def _create(path, content):
    with path.open("xb") as stream:
        stream.write(content)


def _linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _plain_file(path):
    info = path.lstat()
    if _linked(info) or not stat.S_ISREG(info.st_mode):
        raise RuntimeError(f"Expected a regular file, not a link: {path}")
    return path


def _output_parts(root, path):
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        raise RuntimeError("Output must be inside the project directory") from None
    if not parts or any(p in {".", ".."} or p != p.rstrip(" .") or ":" in p for p in parts):
        raise RuntimeError("Expected an isolated output directory inside the project")
    top = parts[0].casefold()
    if top in {"contextmath", "pilot_modeling", "report"} or top.startswith(
        (".", "modeling_", "student_training", "downstream_", "day1_")
    ):
        raise RuntimeError("Output cannot be written inside a historical or hidden directory")
    return parts


def _output_directory(root, out, *, preparing=False):
    path = root / Path(out)
    parts = _output_parts(root, path)
    current = root
    for index, part in enumerate(parts):
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if preparing and index == len(parts) - 1:
                return current
            raise RuntimeError(f"Output directory or its parent does not exist: {current}") from None
        if _linked(info) or not stat.S_ISDIR(info.st_mode):
            raise RuntimeError(f"Output path is not a plain directory: {current}")
        _output_parts(root, current.resolve(strict=True))  # also inspect Windows short-name aliases
    return current


def _source_snapshot(root):
    result, source_hashes = [], {}
    for suite, relative, count in SUITES:
        source_path = root / relative
        if source_path.parent != root:
            parent = source_path.parent.lstat()
            if _linked(parent) or not stat.S_ISDIR(parent.st_mode):
                raise RuntimeError(f"Historical source parent is not a plain directory: {suite}")
        data = _plain_file(source_path).read_bytes()
        source_hashes[relative] = _sha256(data)
        text = data.decode("utf-8")
        if relative.endswith(".jsonl"):
            rows = [json.loads(line) for line in text.split("\n") if line.strip()]
            dataset = None
        else:
            source = json.loads(text)
            if not isinstance(source, dict):
                raise RuntimeError(f"Malformed source file for {suite}")
            rows, dataset = source.get("samples"), source.get("source_dataset")
        if not isinstance(rows, list) or len(rows) != count:
            raise RuntimeError(f"Expected {count} questions from {suite}")
        keys = set()
        for row in rows:
            if not isinstance(row, dict):
                raise RuntimeError(f"Malformed source row in {suite}")
            source_id, question = row.get("source_id"), row.get("question")
            source_dataset = dataset if suite == "student_training_v2" else row.get("source_dataset")
            sample_key = row.get("sample_key", f"{source_dataset}#{source_id}")
            if (type(source_id) not in (int, str) or source_id == "" or
                    not all(isinstance(v, str) and v.strip() for v in (source_dataset, sample_key, question))):
                raise RuntimeError(f"Invalid question or identity in {suite}")
            if sample_key in keys:
                raise RuntimeError(f"Duplicate sample key in {suite}: {sample_key}")
            keys.add(sample_key)
            question_hash = _sha256(question.encode("utf-8"))
            if "question_sha256" in row and row["question_sha256"] != question_hash:
                raise RuntimeError(f"Historical question hash mismatch: {suite}/{sample_key}")
            result.append({"suite": suite, "source_id": source_id, "source_dataset": source_dataset,
                           "sample_key": sample_key, "question": question, "question_sha256": question_hash})
    return result, source_hashes


def load_suites(root):
    """Return all historical questions in released order, projected to six fields."""
    return _source_snapshot(Path(root))[0]


def _freeze(root):
    rows, source_hashes = _source_snapshot(root)
    inputs = b"".join(_json_bytes(row) for row in rows)
    protocol = {
        "schema_version": 1,
        "formalization_version": symbolic.VERSION,
        "system_prompt": symbolic.SYSTEM_PROMPT,
        "system_prompt_sha256": _sha256(symbolic.SYSTEM_PROMPT.encode("utf-8")),
        "suite_counts": {suite: count for suite, _, count in SUITES},
        "source_sha256": source_hashes,
        "inputs_sha256": _sha256(inputs),
        "code_sha256": {p.name: _sha256(p.read_bytes()) for p in (
            Path(__file__), Path(symbolic.__file__), Path(student_setup.__file__),
        )},
        "model": {
            "id": student_setup.MODEL_ID,
            "huggingface_revision": student_setup.HF_REVISION,
            "modelscope_revision": student_setup.MS_REVISION,
            "artifacts": {name: {"bytes": size, "sha256": digest}
                          for name, (size, digest) in student_setup.ARTIFACTS.items()},
            "local_files_only": True,
            "trust_remote_code": False,
        },
        "generation": {**GENERATION, "device_dtype": dict(GENERATION["device_dtype"])},
        "scope": {"syntax_check_only": True, "semantic_equivalence_evaluated": False, "trained": False},
    }
    return protocol, rows, inputs


def prepare(root, out):
    root = Path(root).resolve(strict=True)
    out = _output_directory(root, out, preparing=True)
    exists = out.exists()
    if exists and any(out.iterdir()):
        raise RuntimeError("Output directory is not empty; nothing was overwritten")
    protocol, _, inputs = _freeze(root)
    if not exists:
        out.mkdir()
    out = _output_directory(root, out)
    if any(out.iterdir()):
        raise RuntimeError("Output directory is not empty; nothing was overwritten")
    _create(out / "inputs.jsonl", inputs)
    _create(out / "protocol.json", _json_bytes(protocol))
    return protocol


def verify_protocol(root, out):
    """Verify all frozen bytes against current sources and code; return protocol and rows."""
    root = Path(root).resolve(strict=True)
    out = _output_directory(root, out)
    protocol, rows, inputs = _freeze(root)
    if _plain_file(out / "protocol.json").read_bytes() != _json_bytes(protocol):
        raise RuntimeError("Protocol mismatch: historical sources, code, prompt, or settings changed")
    if _plain_file(out / "inputs.jsonl").read_bytes() != inputs:
        raise RuntimeError("Frozen inputs do not match the historical question bytes")
    return protocol, rows


def _verify_model(model_dir):
    model_dir = Path(model_dir).expanduser().resolve(strict=True)
    if not model_dir.is_dir():
        raise RuntimeError("Model path must be a local directory")
    # Reject alternate checkpoints, tokenizer overrides, and adapters as well as missing artifacts.
    if {p.name for p in model_dir.iterdir()} != set(student_setup.ARTIFACTS):
        raise RuntimeError("Model directory must contain exactly the pinned Qwen checkpoint files")
    for name, expected in student_setup.ARTIFACTS.items():
        if not student_setup.artifact_valid(_plain_file(model_dir / name), expected):
            raise RuntimeError(f"Model artifact checksum mismatch: {name}")
    return model_dir


def _predict(model, tokenizer, generation_config, eos, question, device, torch):
    prompt = tokenizer.apply_chat_template(symbolic.messages_for(question), tokenize=False,
                                           add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                        truncation=GENERATION["truncation"])
    n = encoded["input_ids"].shape[-1]
    limit = GENERATION["max_new_tokens"]
    if n + limit > GENERATION["context_tokens"]:
        return None, "context_overflow", n, 0
    with torch.inference_mode():
        output = model.generate(**encoded.to(device), generation_config=generation_config,
                                use_model_defaults=GENERATION["use_model_defaults"])
    ids = output[0, n:].tolist()
    if ids and ids[-1] in eos:
        # Only remove the terminal EOS; embedded special tokens must not disappear before validation.
        text = tokenizer.decode(ids[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return text, "stop", n, len(ids)
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return text, "length" if len(ids) == limit else "incomplete", n, len(ids)


def run(root, out, model_dir, device="auto"):
    root = Path(root).resolve(strict=True)
    out = _output_directory(root, out)
    if {entry.name for entry in out.iterdir()} - {"protocol.json", "inputs.jsonl"}:
        raise RuntimeError("Unexpected files or an existing run; no retry or overwrite")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be auto, cpu, or cuda")
    protocol, rows = verify_protocol(root, out)
    model_dir = _verify_model(model_dir)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    backend = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if backend == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA inference requires an available BF16-capable GPU")
    target = "cuda:0" if backend == "cuda" else "cpu"
    dtype = GENERATION["device_dtype"][backend]
    protocol_hash = _sha256(_json_bytes(protocol))
    attempt = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": protocol_hash,
        "device_requested": device, "device": target, "dtype": dtype,
        "python_version": sys.version.split()[0], "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
    }
    if backend == "cuda":
        attempt.update(cuda_version=torch.version.cuda, device_name=torch.cuda.get_device_name(0))
    _create(out / "attempt.json", _json_bytes(attempt))

    set_seed(GENERATION["seed"])
    local = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(model_dir, **local)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=getattr(torch, dtype), device_map={"": target}, use_safetensors=True,
        attn_implementation=GENERATION["attention"], **local,
    )
    model.eval()
    eos_ids = model.generation_config.eos_token_id
    if type(eos_ids) is int:
        eos_ids = [eos_ids]
    if not eos_ids or tokenizer.eos_token_id not in eos_ids:
        raise RuntimeError("Pinned model and tokenizer EOS configuration does not match")
    generation_config = GenerationConfig(
        do_sample=GENERATION["do_sample"], num_beams=GENERATION["num_beams"],
        max_new_tokens=GENERATION["max_new_tokens"], eos_token_id=eos_ids,
        pad_token_id=tokenizer.pad_token_id, use_cache=GENERATION["use_cache"],
    )
    totals = dict.fromkeys(STATUSES, 0)
    by_suite = {suite: dict.fromkeys(STATUSES, 0) for suite, _, _ in SUITES}
    with (out / "raw.jsonl").open("xb") as raw, (out / "statements.jsonl").open("xb") as statements:
        for row in rows:
            text, finish, n_in, n_out = _predict(
                model, tokenizer, generation_config, eos_ids, row["question"], target, torch,
            )
            result = symbolic.inspect_symbolic_output(text, finish_reason=finish) if text is not None else {
                "status": "invalid", "reason": finish,
            }
            status = result["status"]
            record = {k: v for k, v in row.items() if k != "question"}
            record.update(status=status, raw_sha256=_sha256(text.encode("utf-8")) if text is not None else None)
            raw_record = dict(record, raw_output=text, finish_reason=finish, prompt_tokens=n_in,
                              completion_tokens=n_out, validation_reason=result.get("reason"))
            if status == "valid":
                record["statement"] = result["statement"]
            elif status == "invalid":
                record["reason"] = "invalid_syntax" if finish == "stop" else finish
            raw.write(_json_bytes(raw_record))
            raw.flush()
            statements.write(_json_bytes(record))
            statements.flush()
            totals[status] += 1
            by_suite[row["suite"]][status] += 1

    verify_protocol(root, out)
    summary = {
        "completed": True, "questions": len(rows), "counts": totals, "by_suite": by_suite,
        "protocol_sha256": protocol_hash, "inputs_sha256": protocol["inputs_sha256"],
        "output_sha256": {name: _sha256((out / name).read_bytes()) for name in RUN_FILES[:-1]},
        **protocol["scope"],
    }
    _create(out / "summary.json", _json_bytes(summary))
    return summary


def _checked_stdin():
    # Redirected CLI input is UTF-8 even on Windows with a legacy system code page.
    text = sys.stdin.buffer.read().decode("utf-8") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
    result = symbolic.inspect_symbolic_output(text)
    if result["status"] == "abstain":
        raise ValueError(f"Formalization unavailable (U+{ord(symbolic.UNAVAILABLE):04X}); no statement to send")
    if result["status"] != "valid":
        raise ValueError(f"Invalid symbolic statement: {result['reason']}")
    return result["statement"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare", help="freeze all six question suites without answers")
    make.add_argument("--output", required=True, type=Path)
    infer = commands.add_parser("run", help="run the pinned local model once against frozen inputs")
    infer.add_argument("--output", required=True, type=Path)
    infer.add_argument("--model-dir", required=True, type=Path)
    infer.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    commands.add_parser("check", help="validate and print the canonical statement from stdin")
    commands.add_parser("solver-input", help="validate stdin and print solver messages without calling an API")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            protocol = prepare(ROOT, args.output)
            print(f"Frozen {sum(protocol['suite_counts'].values())} questions")
        elif args.command == "run":
            print(json.dumps(run(ROOT, args.output, args.model_dir, args.device), ensure_ascii=False))
        else:
            statement = _checked_stdin()
            if args.command == "check":
                print(statement)
            else:
                print(json.dumps(symbolic.solver_messages(statement), ensure_ascii=False))
    except (RuntimeError, ValueError, OSError, ImportError) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
