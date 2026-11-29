import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
try:
    import fcntl
except ModuleNotFoundError:
    fcntl = None
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import stat
import sys
import time
import urllib.error
import urllib.request


FIELDS = (
    "objects_and_variables", "domains_and_ranges",
    "relations_and_constraints", "objective",
)
SYSTEM_PROMPT = (
    "You are a mathematical modeling assistant. Convert the scenario into an equivalent "
    "mathematical problem, not a solution. Return only one JSON object with exactly these "
    "four keys in this order: objects_and_variables, domains_and_ranges, "
    "relations_and_constraints, objective. Each value must be a nonempty array of short "
    "English strings. Define the objects and symbols; state their domains and ranges; "
    "state the relations and constraints; state precisely what must be found, counted, "
    "optimized, or characterized and its required answer form. Preserve numerical data, "
    "units, strict inequalities, quantifiers, time order, and uncertainty in the scenario. "
    "Do not add restrictions merely because a variable has a physical name. If you use "
    "a conventional interpretation, identify it explicitly. Do not calculate answers, "
    "simplify the task by solving it, derive optimality conditions, or give a proof. "
    "Use plain mathematical notation inside strings, without LaTeX backslash commands. "
    "Do not include Markdown fences, explanations outside the JSON object, or extra keys."
)
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_PATH = Path("/home/ubuntu/nlp-data/models/Qwen3-4B-Instruct-2507")
KEY_PATH = Path("/home/ubuntu/nlp-data/.secrets/deepseek.key")
ENDPOINT = "https://api.deepseek.com/chat/completions"
TEACHER_MODEL = "deepseek-v4-pro"
MAX_OUTPUT_TOKENS = 1536
PEAK_INPUT_PRICE = Decimal("9.0")
PEAK_OUTPUT_PRICE = Decimal("27.0")
API_BUDGET_CNY = Decimal("5.0")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def emit(**values):
    print(json.dumps(values, ensure_ascii=False), flush=True)


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def create_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def inspect_output(raw, finish_reason):
    result = {"strict_json": False, "schema_valid": False,
              "truncated": finish_reason == "length", "structured_label": None}
    try:
        parsed = json.loads(raw, object_pairs_hook=reject_duplicate_keys)
    except (ValueError, TypeError):
        result["format_error"] = "not_one_strict_json_object"
        return result
    result["strict_json"] = isinstance(parsed, dict)
    if not isinstance(parsed, dict) or set(parsed) != set(FIELDS):
        result["format_error"] = "unexpected_fields"
        return result
    if not all(isinstance(parsed[key], list) and parsed[key]
               and all(isinstance(text, str) and text.strip() for text in parsed[key])
               for key in FIELDS):
        result["format_error"] = "expected_nonempty_string_arrays"
        return result
    result["schema_valid"] = True
    result["structured_label"] = {key: parsed[key] for key in FIELDS}
    return result


def normalize_singleton_fields(raw):
    try:
        parsed = json.loads(raw, object_pairs_hook=reject_duplicate_keys)
    except (ValueError, TypeError):
        return None, []
    if not isinstance(parsed, dict) or set(parsed) != set(FIELDS):
        return None, []
    normalized = {}
    wrapped = []
    for key in FIELDS:
        value = parsed[key]
        if isinstance(value, str) and value.strip():
            normalized[key] = [value]
            wrapped.append(key)
        elif isinstance(value, list) and value and all(isinstance(s, str) and s.strip() for s in value):
            normalized[key] = value
        else:
            return None, []
    return normalized, wrapped


def peak_usage_cost(usage):
    return (Decimal(str(usage["prompt_tokens"])) * PEAK_INPUT_PRICE
            + Decimal(str(usage["completion_tokens"])) * PEAK_OUTPUT_PRICE) / Decimal("1000000")


def request_cost_bound(question):
    input_bound = len((SYSTEM_PROMPT + question).encode("utf-8")) + 1024
    return (Decimal(input_bound) * PEAK_INPUT_PRICE
            + Decimal(MAX_OUTPUT_TOKENS) * PEAK_OUTPUT_PRICE) / Decimal("1000000")


def generation_split(selection, role):
    defaults = {"student": "pilot_dev", "teacher": "pilot_train", "teacher_dev": "pilot_dev"}
    split = selection.get("generation_splits", {}).get(role, defaults[role])
    expected_suffix = "_train" if role == "teacher" else "_dev"
    if split not in selection["counts"] or not split.endswith(expected_suffix):
        raise RuntimeError("Generation on a frozen test split or unexpected split is forbidden")
    return split


def load_frozen_evaluation(root):
    manifest = json.loads((root / "modeling_eval50_selection.json").read_text(encoding="utf-8"))
    if (manifest["counts"] != {"evaluation_test": 50}
            or manifest["source_dataset"] != "ContextMATH/MATH-500/SG"
            or manifest["source_file"] != "ContextMATH/data/MATH-500/SG.jsonl"
            or manifest["questions_file"] != "modeling_eval50_questions.jsonl"):
        raise RuntimeError("Unexpected frozen evaluation definition")
    source_path = root / manifest["source_file"]
    if sha256_bytes(source_path.read_bytes()) != manifest["source_sha256"]:
        raise RuntimeError("The frozen evaluation source changed")
    prior = {}
    for name in ["day1_selection.json", "modeling_challenge_selection.json"]:
        path = root / name
        if sha256_bytes(path.read_bytes()) != manifest["prior_selection_sha256"][name]:
            raise RuntimeError("A prior split changed after evaluation was frozen")
        prior[name] = json.loads(path.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    ids = {sample["source_id"] for sample in samples}
    if len(samples) != 50 or len(ids) != 50 or any(sample["split"] != "evaluation_test" for sample in samples):
        raise RuntimeError("Evaluation requires 50 distinct original test problems")
    if [sample["source_id"] for sample in samples] != sorted(ids):
        raise RuntimeError("The frozen evaluation order changed")
    if Counter(sample["modeling_level"] for sample in samples) != manifest["composition"]["modeling_level_counts"]:
        raise RuntimeError("Evaluation difficulty strata changed")
    origins = Counter(sample["origin"] for sample in samples)
    if origins != {"previous_unrun_holdout": 6, "new_original": 44}:
        raise RuntimeError("The six prior holdouts and 44 new originals changed")
    old = prior["day1_selection.json"]
    challenge = prior["modeling_challenge_selection.json"]
    held_out = {s["source_id"] for s in challenge["samples"] if s["split"] == "challenge_test"}
    carried = {s["source_id"] for s in samples if s["origin"] == "previous_unrun_holdout"}
    if held_out != carried or carried != set(manifest["previous_holdout_ids"]):
        raise RuntimeError("The previous test originals were not retained")
    used = {s["source_id"] for s in old["samples"]} | set(old["excluded_source_ids"])
    used |= {s["source_id"] for s in challenge["samples"] if s["split"] != "challenge_test"}
    used |= {s["source_id"] for s in challenge["quality_exclusions"]}
    used |= {s["source_id"] for s in manifest["additional_quality_exclusions"]}
    if ids & used:
        raise RuntimeError("A training, development, duplicate or rejected original entered evaluation")
    sources = {}
    for line_number, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if row["id"] in sources:
                raise RuntimeError("Duplicate original ID in evaluation source")
            sources[row["id"]] = (line_number, row)
    records = []
    original_texts = set()
    prior_originals = {" ".join(sources[i][1]["ori_question"].split()) for i in used if i in sources}
    for sample in samples:
        line_number, row = sources[sample["source_id"]]
        original = " ".join(row["ori_question"].split())
        if line_number != sample["source_line"] or original in original_texts or original in prior_originals:
            raise RuntimeError("Evaluation provenance or original-problem independence failed")
        original_texts.add(original)
        records.append({"source_dataset": manifest["source_dataset"], "source_id": sample["source_id"],
                        "source_line": line_number, "split": "evaluation_test", "question": row["question"]})
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    if sha256_bytes(text.encode("utf-8")) != manifest["questions_sha256"]:
        raise RuntimeError("The answer-free evaluation questions changed")
    return manifest, records, source_path


def export_frozen_evaluation(root):
    manifest, records, _ = load_frozen_evaluation(root)
    path = root / manifest["questions_file"]
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    if path.exists():
        if path.read_bytes() != text.encode("utf-8"):
            raise RuntimeError("An existing evaluation artifact would change; no overwrite performed")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    emit(stage="frozen_evaluation_ready", samples=len(records),
         level_counts=manifest["composition"]["modeling_level_counts"],
         model_predictions_generated=False, path=str(path))


def load_inputs(root, selection_file="day1_selection.json"):
    if selection_file not in {"day1_selection.json", "modeling_challenge_selection.json"}:
        raise RuntimeError("Unknown selection file")
    selection_path = root / selection_file
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("selection_file", "day1_selection.json") != selection_file:
        raise RuntimeError("Selection provenance does not match the supplied file")
    source_path = root / selection["source_file"]
    sources = {}
    for line_number, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in sources:
            raise RuntimeError("Duplicate source ID")
        sources[row["id"]] = (line_number, row)
    samples = selection["samples"]
    if Counter(sample["split"] for sample in samples) != selection["counts"]:
        raise RuntimeError("The declared split counts changed")
    if len({sample["source_id"] for sample in samples}) != len(samples):
        raise RuntimeError("Training, development or test original IDs overlap")
    if selection_file == "modeling_challenge_selection.json":
        if sha256_bytes(source_path.read_bytes()) != selection["source_sha256"]:
            raise RuntimeError("The challenge source changed")
        rules = root / selection["difficulty_rules_file"]
        if sha256_bytes(rules.read_bytes()) != selection["difficulty_rules_sha256"]:
            raise RuntimeError("The challenge difficulty rules changed")
        old = json.loads((root / "day1_selection.json").read_text(encoding="utf-8"))
        used = {item["source_id"] for item in old["samples"]} | set(old["excluded_source_ids"])
        if used & {sample["source_id"] for sample in samples}:
            raise RuntimeError("A challenge original was already used in the old pilot")
    if (root / "modeling_eval50_selection.json").is_file():
        evaluation, _, _ = load_frozen_evaluation(root)
        reserved = {s["source_id"] for s in evaluation["samples"]}
        reserved |= {i for group in evaluation["original_alias_groups"] for i in group["alias_source_ids"]}
        if selection["source_dataset"] == evaluation["source_dataset"]:
            if any(s["source_id"] in reserved and not s["split"].endswith("_test") for s in samples):
                raise RuntimeError("A frozen evaluation original or variant cannot enter training or development")
    for role in ["student", "teacher", "teacher_dev"]:
        generation_split(selection, role)
    for sample in samples:
        if sources[sample["source_id"]][0] != sample["source_line"]:
            raise RuntimeError("Source ID and source line disagree")
    return selection, sources, source_path


def expected_config(root, selection, source_path):
    model_manifest = root / ".student-setup" / "model_manifest.json"
    configuration = {
        "schema_version": 1,
        "run_name": selection.get("run_name", "pilot_modeling_v1"),
        "system_prompt": SYSTEM_PROMPT,
        "prompt_sha256": sha256_bytes(SYSTEM_PROMPT.encode("utf-8")),
        "selection_sha256": sha256_bytes((root / selection.get("selection_file", "day1_selection.json")).read_bytes()),
        "source_sha256": sha256_bytes(source_path.read_bytes()),
        "model_manifest_sha256": sha256_bytes(model_manifest.read_bytes()),
        "source_dataset": selection["source_dataset"],
        "selection_revision": selection["selection_revision"],
        "student": {"model_id": MODEL_ID, "model_path": str(MODEL_PATH),
                    "task_specific_adapter": None, "seed": 42, "dtype": "bfloat16",
                    "decoding": "greedy", "max_new_tokens": MAX_OUTPUT_TOKENS,
                    "max_total_tokens": 4096},
        "teacher": {"model": TEACHER_MODEL, "endpoint": ENDPOINT,
                    "official_version_reference": "DeepSeek-V4-Pro-0813",
                    "thinking": {"type": "disabled"}, "temperature": 0,
                    "top_p": 1, "max_tokens": MAX_OUTPUT_TOKENS,
                    "response_format": {"type": "text"}, "automatic_retries": 0,
                    "budget_cny": str(API_BUDGET_CNY),
                    "price_reference_date": "2026-11-28",
                    "cost_estimate": "conservative_peak_price_without_cache_discount",
                    "peak_input_cny_per_million": str(PEAK_INPUT_PRICE),
                    "peak_output_cny_per_million": str(PEAK_OUTPUT_PRICE)},
        "evaluation": {"student_split": generation_split(selection, "student"),
                       "teacher_split": generation_split(selection, "teacher"),
                       "model_inputs": "system_prompt_and_question_only",
                       "semantic_review": "assistant_review_not_independent_human_gold",
                       "pilot_is_not_final_test": True},
    }
    if selection.get("selection_file") == "modeling_challenge_selection.json":
        configuration["evaluation"]["teacher_development_split"] = generation_split(selection, "teacher_dev")
        configuration["evaluation"]["frozen_test_split"] = "challenge_test"
        configuration["difficulty_rules_sha256"] = selection["difficulty_rules_sha256"]
    return configuration


def verify_config(root, output, selection, source_path):
    path = output / "config.json"
    expected = expected_config(root, selection, source_path)
    if json.loads(path.read_text(encoding="utf-8"))["configuration"] != expected:
        raise RuntimeError("Frozen configuration or inputs changed; no generation performed")
    return expected


def initialize(root, output, selection_file="day1_selection.json"):
    selection, _, source_path = load_inputs(root, selection_file)
    if output.exists():
        verify_config(root, output, selection, source_path)
        emit(stage="configuration_already_frozen", directory=str(output))
        return
    if not output.parent.is_dir():
        raise RuntimeError("Run output parent must exist")
    output.mkdir()
    create_json(output / "config.json", {
        "created_at_utc": utc_now(),
        "configuration": expected_config(root, selection, source_path),
    })
    emit(stage="configuration_frozen", directory=str(output))


def record_base(sample, selection, question, condition):
    return {"source_dataset": selection["source_dataset"], "source_id": sample["source_id"],
            "source_line": sample["source_line"], "split": sample["split"],
            "condition": condition, "created_at_utc": utc_now(),
            "prompt_sha256": sha256_bytes(SYSTEM_PROMPT.encode("utf-8")),
            "question_sha256": sha256_bytes(question.encode("utf-8")),
            "ai_generated": True}


def existing_ids(path, condition):
    rows = load_jsonl(path) if path.exists() else []
    if any(row["condition"] != condition for row in rows):
        raise RuntimeError("Mixed model conditions in output file")
    ids = {row["source_id"] for row in rows}
    if len(ids) != len(rows):
        raise RuntimeError("Duplicate generation records")
    if any(row.get("request_status") != "success" for row in rows):
        raise RuntimeError("A previous failed request requires explicit review; not retried automatically")
    return ids, rows


def generate_student_record(model, tokenizer, sample, selection, question):
    import torch

    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
    prompt_tokens = encoded["input_ids"].shape[1]
    if prompt_tokens + MAX_OUTPUT_TOKENS > 4096:
        raise RuntimeError("Input would exceed the frozen context budget; no truncation allowed")
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **encoded, max_new_tokens=MAX_OUTPUT_TOKENS, do_sample=False,
            temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    ids = generated[0, prompt_tokens:].tolist()
    finish = "stop" if ids and ids[-1] == tokenizer.eos_token_id else "length"
    raw = tokenizer.decode(ids, skip_special_tokens=True)
    row = record_base(sample, selection, question, "student_unmodified")
    row.update(request_status="success", raw_output=raw, finish_reason=finish,
               prompt_tokens=prompt_tokens, completion_tokens=len(ids),
               elapsed_seconds=round(seconds, 4),
               peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 1024 ** 3, 4),
               model_id=MODEL_ID, transformers_version=importlib.metadata.version("transformers"))
    row.update(inspect_output(raw, finish))
    return row


def student_baseline(root, output, selection_file="day1_selection.json"):
    selection, sources, source_path = load_inputs(root, selection_file)
    verify_config(root, output, selection, source_path)
    split = generation_split(selection, "student")
    path = output / "student_baseline_dev.jsonl"
    done, rows = existing_ids(path, "student_unmodified")
    allowed = {s["source_id"] for s in selection["samples"] if s["split"] == split}
    if not done <= allowed or any(row["split"] != split for row in rows):
        raise RuntimeError("Existing baseline contains a non-development original")
    pending = [s for s in selection["samples"] if s["split"] == split and s["source_id"] not in done]
    if not pending:
        emit(stage="student_baseline_already_complete")
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", local_files_only=True, trust_remote_code=False,
    )
    model.eval()
    if hasattr(model, "peft_config"):
        raise RuntimeError("A task-specific adapter contaminated the baseline")
    for sample in pending:
        question = sources[sample["source_id"]][1]["question"]
        row = generate_student_record(model, tokenizer, sample, selection, question)
        append_jsonl(path, row)
        emit(stage="student_generated", source_id=sample["source_id"],
             schema_valid=row["schema_valid"], truncated=row["truncated"], seconds=row["elapsed_seconds"])


def eval50_before_configuration(root, versions, gpu, cuda, model_manifest_sha256):
    original = json.loads((root / "modeling_challenge" / "config.json").read_text(encoding="utf-8"))["configuration"]
    student = {**original["student"], "model_path": Path(original["student"]["model_path"]).as_posix()}
    expected = {"model_id": MODEL_ID, "model_path": MODEL_PATH.as_posix(),
                "task_specific_adapter": None, "seed": 42, "dtype": "bfloat16",
                "decoding": "greedy", "max_new_tokens": MAX_OUTPUT_TOKENS, "max_total_tokens": 4096}
    if student != expected or original["system_prompt"] != SYSTEM_PROMPT:
        raise RuntimeError("The original student generation settings changed")
    if original["model_manifest_sha256"] != model_manifest_sha256:
        raise RuntimeError("The original base-model manifest changed")
    manifest = json.loads((root / "modeling_eval50_selection.json").read_text(encoding="utf-8"))
    return {
        "schema_version": 1, "run_name": "eval50_before_training_v1", "condition": "student_unmodified",
        "system_prompt": SYSTEM_PROMPT, "prompt_sha256": sha256_bytes(SYSTEM_PROMPT.encode("utf-8")),
        "selection_sha256": sha256_bytes((root / "modeling_eval50_selection.json").read_bytes()),
        "questions_sha256": manifest["questions_sha256"], "model_manifest_sha256": model_manifest_sha256,
        "student": expected, "software_versions": versions, "python": sys.version.split()[0],
        "gpu": gpu, "cuda": cuda, "attention_implementation": "sdpa",
        "model_input_policy": "system_prompt_and_frozen_question_only",
        "parameters_updated": False, "optimizer_steps": 0, "teacher_api_calls": 0,
        "test_exposure_policy": "User-authorized pre-training baseline; do not select questions, prompts or training parameters from these outputs.",
        "retry_policy": "Do not regenerate saved records or automatically retry failed or uncertain samples.",
    }


def validate_eval50_before_rows(rows, records, configuration_sha256):
    allowed = {r["source_id"]: r for r in records}
    done = set()
    for row in rows:
        source_id = row.get("source_id")
        if source_id not in allowed or source_id in done:
            raise RuntimeError("Foreign or duplicate original in the saved pre-training baseline")
        source = allowed[source_id]
        if (row.get("request_status") != "success" or row.get("condition") != "student_unmodified"
                or row.get("model_id") != MODEL_ID or row.get("split") != "evaluation_test"
                or row.get("source_dataset") != source["source_dataset"]
                or row.get("source_line") != source["source_line"]
                or row.get("question_sha256") != sha256_bytes(source["question"].encode("utf-8"))
                or row.get("prompt_sha256") != sha256_bytes(SYSTEM_PROMPT.encode("utf-8"))
                or row.get("before_configuration_sha256") != configuration_sha256
                or "task_specific_adapter" not in row or row["task_specific_adapter"] is not None
                or row.get("parameters_updated") is not False or not isinstance(row.get("raw_output"), str)):
            raise RuntimeError("Saved baseline provenance failed; no automatic regeneration or retry")
        inspected = inspect_output(row["raw_output"], row.get("finish_reason"))
        if any(row.get(key) != inspected[key] for key in ["strict_json", "schema_valid", "truncated"]):
            raise RuntimeError("Saved output format metadata changed")
        done.add(source_id)
    return done


def validate_eval50_before_events(events, done, allowed):
    started = [event["source_id"] for event in events if event.get("event") == "sample_started"]
    if len(started) != len(set(started)) or not set(started) <= allowed:
        raise RuntimeError("Repeated or foreign generation attempt in the baseline ledger")
    if set(started) - done:
        raise RuntimeError("A previous sample attempt is incomplete; preserve it and request review, not automatic retry")


def eval50_before_summary(rows, manifest, raw_sha256, configuration_sha256):
    expected = {s["source_id"] for s in manifest["samples"]}
    if len(rows) != 50 or {r["source_id"] for r in rows} != expected:
        raise RuntimeError("The 50-question pre-training baseline is incomplete")
    levels = {s["source_id"]: s["modeling_level"] for s in manifest["samples"]}
    return {
        "schema_version": 1, "condition": "student_unmodified", "samples": 50,
        "successful_generations": sum(r["request_status"] == "success" for r in rows),
        "strict_schema_valid": sum(r["schema_valid"] for r in rows),
        "truncated_outputs": sum(r["truncated"] for r in rows),
        "empty_outputs": sum(not r["raw_output"].strip() for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "generation_seconds_excluding_load": round(sum(r["elapsed_seconds"] for r in rows), 4),
        "peak_allocated_gib": max(r["peak_allocated_gib"] for r in rows),
        "by_modeling_level": {
            level: {"samples": sum(levels[r["source_id"]] == level for r in rows),
                    "strict_schema_valid": sum(r["schema_valid"] and levels[r["source_id"]] == level for r in rows),
                    "truncated_outputs": sum(r["truncated"] and levels[r["source_id"]] == level for r in rows)}
            for level in ["standard", "complex"]
        },
        "model_id": MODEL_ID, "task_specific_adapter": None, "parameters_updated": False,
        "optimizer_steps": 0, "teacher_api_calls": 0, "semantic_accuracy": None,
        "semantic_review_performed": False, "before_configuration_sha256": configuration_sha256,
        "raw_outputs_sha256": raw_sha256, "last_output_created_at_utc": rows[-1]["created_at_utc"],
        "test_exposure_status": "Pre-training generation completed; outputs must not guide training or question selection.",
        "frozen_manifest_status_is_historical": True,
    }


def run_eval50_before(root):
    manifest, records, _ = load_frozen_evaluation(root)
    questions_path = root / manifest["questions_file"]
    if sha256_bytes(questions_path.read_bytes()) != manifest["questions_sha256"] or load_jsonl(questions_path) != records:
        raise RuntimeError("The actual answer-free input file does not match the frozen questions")
    output = root / "modeling_eval50"
    if output.exists() and (output.is_symlink() or not output.is_dir()):
        raise RuntimeError("Unexpected evaluation output path type")
    if not output.exists():
        output.mkdir()
    with (output / "before.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from student_setup import ARTIFACTS, EXPECTED_PACKAGES, artifact_valid

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA and BF16 are required for the frozen baseline")
        versions = {name: importlib.metadata.version(name) for name in EXPECTED_PACKAGES}
        if any(versions[name].split("+")[0] != version for name, version in EXPECTED_PACKAGES.items()):
            raise RuntimeError("The independent student environment changed")
        model_manifest_path = root / ".student-setup" / "model_manifest.json"
        configuration = eval50_before_configuration(
            root, versions, torch.cuda.get_device_name(0), torch.version.cuda,
            sha256_bytes(model_manifest_path.read_bytes()),
        )
        config_path = output / "before_config.json"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8"))["configuration"] != configuration:
                raise RuntimeError("Existing pre-training configuration differs; not overwritten")
        else:
            create_json(config_path, {"created_at_utc": utc_now(), "configuration": configuration})
        configuration_sha256 = sha256_bytes(config_path.read_bytes())
        raw_path = output / "student_before_raw.jsonl"
        rows = load_jsonl(raw_path) if raw_path.exists() else []
        done = validate_eval50_before_rows(rows, records, configuration_sha256)
        events_path = output / "before_events.jsonl"
        events = load_jsonl(events_path) if events_path.exists() else []
        allowed = {r["source_id"] for r in records}
        validate_eval50_before_events(events, done, allowed)
        pending = [record for record in records if record["source_id"] not in done]
        if pending and (output / "before_summary.json").exists():
            raise RuntimeError("A prior baseline summary exists but raw records are missing; preserve the archive, not regenerate")
        if pending:
            if MODEL_PATH.is_symlink() or (MODEL_PATH / "adapter_config.json").exists():
                raise RuntimeError("The baseline must load the official base checkpoint without an adapter")
            for name, expected in ARTIFACTS.items():
                if not artifact_valid(MODEL_PATH / name, expected):
                    raise RuntimeError(f"Official base-checkpoint integrity failed: {name}")
            torch.manual_seed(42)
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True, trust_remote_code=False)
            for record in pending:
                prompt = tokenizer.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": record["question"]}],
                    tokenize=False, add_generation_prompt=True,
                )
                if len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) + MAX_OUTPUT_TOKENS > 4096:
                    raise RuntimeError("A baseline input would be truncated; no generation performed")
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_PATH, dtype=torch.bfloat16, device_map={"": 0},
                attn_implementation="sdpa", local_files_only=True, trust_remote_code=False,
            )
            if hasattr(model, "peft_config") or any("lora_" in name for name, _ in model.named_parameters()):
                raise RuntimeError("An adapter contaminated the official unmodified student")
            model.requires_grad_(False)
            model.eval()
            emit(stage="eval50_base_model_loaded", remaining=len(pending), adapter=None, parameters_updated=False)
            for record in pending:
                source_id = record["source_id"]
                append_jsonl(events_path, {"event": "sample_started", "source_id": source_id,
                                           "created_at_utc": utc_now(), "before_configuration_sha256": configuration_sha256})
                try:
                    row = generate_student_record(model, tokenizer, record, manifest, record["question"])
                except Exception as error:
                    row = record_base(record, manifest, record["question"], "student_unmodified")
                    row.update(request_status="generation_error", error_type=type(error).__name__,
                               before_configuration_sha256=configuration_sha256)
                    append_jsonl(raw_path, row)
                    append_jsonl(events_path, {"event": "sample_failed", "source_id": source_id, "created_at_utc": utc_now()})
                    raise RuntimeError(f"Generation failed for original {source_id}; saved and not automatically retried") from error
                row.update(task_specific_adapter=None, parameters_updated=False,
                           before_configuration_sha256=configuration_sha256)
                append_jsonl(raw_path, row)
                rows.append(row)
                done.add(source_id)
                append_jsonl(events_path, {"event": "sample_finished", "source_id": source_id, "created_at_utc": utc_now()})
                emit(stage="eval50_before_generated", source_id=source_id, completed=len(done), total=50,
                     schema_valid=row["schema_valid"], truncated=row["truncated"], seconds=row["elapsed_seconds"])
        validate_eval50_before_rows(rows, records, configuration_sha256)
        summary = eval50_before_summary(rows, manifest, sha256_bytes(raw_path.read_bytes()), configuration_sha256)
        summary_path = output / "before_summary.json"
        if summary_path.exists():
            if json.loads(summary_path.read_text(encoding="utf-8")) != summary:
                raise RuntimeError("Existing baseline summary differs; not overwritten")
        else:
            create_json(summary_path, summary)
        emit(stage="eval50_before_complete", samples=50, strict_schema_valid=summary["strict_schema_valid"],
             truncated=summary["truncated_outputs"], semantic_accuracy=None, parameters_updated=False)


def teacher_generate(root, output, limit, selection_file="day1_selection.json", development=False):
    selection, sources, source_path = load_inputs(root, selection_file)
    configuration = verify_config(root, output, selection, source_path)
    if development and selection_file == "day1_selection.json":
        raise RuntimeError("Development teacher diagnostics require the frozen challenge configuration")
    split = generation_split(selection, "teacher_dev" if development else "teacher")
    path = output / ("teacher_dev_raw.jsonl" if development else "teacher_train_raw.jsonl")
    done, rows = existing_ids(path, "deepseek_teacher")
    allowed = {s["source_id"] for s in selection["samples"] if s["split"] == split}
    if not done <= allowed or any(row["split"] != split for row in rows):
        raise RuntimeError("Existing teacher records do not match the permitted split")
    pending = [s for s in selection["samples"] if s["split"] == split and s["source_id"] not in done]
    if limit is not None:
        pending = pending[:limit]
    if not pending:
        emit(stage="teacher_batch_already_complete")
        return
    mode = stat.S_IMODE(KEY_PATH.stat().st_mode)
    if mode != 0o600 or KEY_PATH.is_symlink():
        raise RuntimeError("The private API key file must be a regular mode-600 file")
    key = KEY_PATH.read_text(encoding="utf-8").strip()
    if not key.startswith("sk-") or any(c.isspace() for c in key):
        raise RuntimeError("Invalid private key configuration")
    other_path = output / ("teacher_train_raw.jsonl" if development else "teacher_dev_raw.jsonl")
    _, other_rows = existing_ids(other_path, "deepseek_teacher")
    spent_bound = sum(Decimal(row["reserved_peak_cost_bound_cny"]) for row in rows + other_rows)
    parameters = {k: configuration["teacher"][k]
                  for k in ["model", "thinking", "temperature", "top_p", "max_tokens", "response_format"]}
    for sample in pending:
        question = sources[sample["source_id"]][1]["question"]
        reserve = request_cost_bound(question)
        if spent_bound + reserve > API_BUDGET_CNY:
            raise RuntimeError("The fixed API cost reserve would exceed the run budget")
        spent_bound += reserve
        request_body = {**parameters, "stream": False,
                        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                     {"role": "user", "content": question}]}
        request = urllib.request.Request(
            ENDPOINT, data=json.dumps(request_body).encode("utf-8"), method="POST",
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        row = record_base(sample, selection, question, "deepseek_teacher")
        row["reserved_peak_cost_bound_cny"] = str(reserve)
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            row.update(request_status="http_error", http_status=error.code)
            append_jsonl(path, row)
            raise RuntimeError(f"Teacher API returned HTTP {error.code}; no automatic retry") from None
        except (urllib.error.URLError, TimeoutError, ValueError):
            row.update(request_status="transport_or_response_error")
            append_jsonl(path, row)
            raise RuntimeError("Teacher request failed; possible usage is reserved and no automatic retry performed") from None
        choice = payload["choices"][0]
        raw = choice["message"].get("content") or ""
        usage = payload.get("usage", {})
        if not all(isinstance(usage.get(k), int) for k in ["prompt_tokens", "completion_tokens"]):
            row.update(request_status="missing_usage", raw_output=raw)
            append_jsonl(path, row)
            raise RuntimeError("Usage metadata missing; stop further API generation")
        row.update(request_status="success", raw_output=raw,
                   finish_reason=choice.get("finish_reason"), api_request_id=payload.get("id"),
                   response_model=payload.get("model"), usage=usage,
                   elapsed_seconds=round(time.perf_counter() - started, 4),
                   estimated_peak_cost_cny=str(peak_usage_cost(usage)))
        row.update(inspect_output(raw, row["finish_reason"]))
        append_jsonl(path, row)
        emit(stage="teacher_generated", source_id=sample["source_id"],
             schema_valid=row["schema_valid"], truncated=row["truncated"],
             completion_tokens=usage["completion_tokens"],
             estimated_peak_cost_cny=row["estimated_peak_cost_cny"])
    key = None


def materialize_reviewed_data(root, output):
    selection, sources, source_path = load_inputs(root)
    verify_config(root, output, selection, source_path)
    raw = load_jsonl(output / "teacher_train_raw.jsonl")
    student = load_jsonl(output / "student_baseline_dev.jsonl")
    review = json.loads((output / "teacher_review.json").read_text(encoding="utf-8"))
    student_review = json.loads((output / "student_baseline_review.json").read_text(encoding="utf-8"))
    by_id = {row["source_id"]: row for row in review["samples"]}
    train_ids = {s["source_id"] for s in selection["samples"] if s["split"] == "pilot_train"}
    dev_ids = {s["source_id"] for s in selection["samples"] if s["split"] == "pilot_dev"}
    if len(raw) != 40 or set(by_id) != train_ids or {r["source_id"] for r in raw} != train_ids:
        raise RuntimeError("Teacher output/review IDs do not match the frozen training pool")
    if len(student) != 10 or {r["source_id"] for r in student} != dev_ids:
        raise RuntimeError("The baseline does not cover the frozen development pool")
    accepted = []
    rejected = []
    for row in raw:
        item = by_id[row["source_id"]]
        question = sources[row["source_id"]][1]["question"]
        if row["question_sha256"] != sha256_bytes(question.encode("utf-8")):
            raise RuntimeError("Teacher input no longer matches its source question")
        label, wrapped = normalize_singleton_fields(row["raw_output"])
        if item["accept_for_training"]:
            if (row["split"] != "pilot_train" or row["request_status"] != "success"
                    or row["truncated"] or not item["semantic_equivalent"]
                    or not item["modeling_only"] or label is None):
                raise RuntimeError("An invalid or unreviewed example was accepted")
            accepted.append({
                "source_dataset": row["source_dataset"], "source_id": row["source_id"],
                "split": "pilot_train",
                "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user", "content": question}],
                "completion": [{"role": "assistant", "content": json.dumps(label, ensure_ascii=False, indent=2)}],
                "teacher_model": row["response_model"],
                "teacher_raw_output_sha256": sha256_bytes(row["raw_output"].encode("utf-8")),
                "format_conversion": {"single_strings_wrapped": wrapped,
                                      "canonical_json_serialization": True, "semantic_edit": False},
                "reviewer": "assistant",
            })
        else:
            rejected.append({"source_id": row["source_id"], "issues": item["issues"], "note": item["note"]})
    if len(accepted) != review["summary"]["accepted_for_training"]:
        raise RuntimeError("Review counts do not match the accepted examples")
    for name, values in [("teacher_train_accepted.jsonl", accepted), ("teacher_train_rejected.jsonl", rejected)]:
        path = output / name
        text = "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values)
        if path.exists():
            if path.read_text(encoding="utf-8") != text:
                raise RuntimeError("An existing supervised artifact would change")
        else:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
    summary = {
        "student_development": {**student_review["summary"],
                                "prompt_tokens": sum(r["prompt_tokens"] for r in student),
                                "completion_tokens": sum(r["completion_tokens"] for r in student),
                                "generation_seconds_excluding_load": round(sum(r["elapsed_seconds"] for r in student), 4)},
        "teacher_training_pool": {**review["summary"],
                                  "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in raw),
                                  "completion_tokens": sum(r["usage"]["completion_tokens"] for r in raw),
                                  "estimated_peak_price_upper_cny": str(sum(Decimal(r["estimated_peak_cost_cny"]) for r in raw)),
                                  "reserved_peak_cost_bound_cny": str(sum(Decimal(r["reserved_peak_cost_bound_cny"]) for r in raw)),
                                  "actual_bill_verified": False},
        "accepted_ids": [r["source_id"] for r in accepted],
        "rejected_ids": [r["source_id"] for r in rejected],
        "train_development_overlap": len({r["source_id"] for r in accepted} & dev_ids),
        "teacher_student_sets_differ": True, "formal_training_performed": False,
        "independent_human_gold": False,
        "accepted_data_sha256": sha256_bytes((output / "teacher_train_accepted.jsonl").read_bytes()),
    }
    path = output / "run_summary.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != summary:
            raise RuntimeError("An existing summary would change")
    else:
        create_json(path, summary)
    emit(stage="reviewed_data_ready", accepted=len(accepted), rejected=len(rejected),
         train_development_overlap=summary["train_development_overlap"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["init", "baseline", "teacher", "prepare", "export-evaluation", "baseline-evaluation"])
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--selection-file", default="day1_selection.json",
                        choices=["day1_selection.json", "modeling_challenge_selection.json"])
    parser.add_argument("--teacher-development", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    challenge = args.selection_file == "modeling_challenge_selection.json"
    output = root / ("modeling_challenge" if challenge else "pilot_modeling")
    if args.limit is not None and (args.phase != "teacher" or args.limit <= 0):
        parser.error("--limit is a positive new-teacher-request count")
    if args.teacher_development and (args.phase != "teacher" or not challenge):
        parser.error("Teacher development diagnostics require the challenge teacher phase")
    if args.phase == "prepare" and challenge:
        parser.error("The old 40-example training materializer cannot prepare challenge diagnostics")
    if args.phase == "baseline-evaluation":
        if challenge:
            parser.error("The pre-training baseline uses exactly the frozen 50-question evaluation")
        run_eval50_before(root)
        return
    if args.phase == "export-evaluation":
        if challenge:
            parser.error("The evaluation export uses its own frozen manifest, not a training selection")
        export_frozen_evaluation(root)
        return
    if args.phase == "init":
        initialize(root, output, args.selection_file)
        return
    with (output / (args.phase + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"baseline": lambda: student_baseline(root, output, args.selection_file),
         "teacher": lambda: teacher_generate(root, output, args.limit,
                                             args.selection_file, args.teacher_development),
         "prepare": lambda: materialize_reviewed_data(root, output)}[args.phase]()


if __name__ == "__main__":
    main()
