import argparse
from collections import Counter
try:
    import fcntl
except ModuleNotFoundError:
    fcntl = None
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time

import modeling_pilot as pilot


ROOT = Path(__file__).resolve().parent
CONFIG_FILE = "student_train_config.json"


def write_once_json(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise RuntimeError(f"Existing artifact differs: {path.name}")
    else:
        pilot.create_json(path, value)


def write_once_jsonl(path, rows):
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if path.exists():
        if path.read_bytes() != text.encode("utf-8"):
            raise RuntimeError(f"Existing artifact differs: {path.name}")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)


def data_hash(path):
    return pilot.sha256_bytes(path.read_bytes())


def prepare_training(root):
    config = json.loads((root / CONFIG_FILE).read_text(encoding="utf-8"))
    old_selection, sources, _ = pilot.load_inputs(root)
    challenge, _, _ = pilot.load_inputs(root, "modeling_challenge_selection.json")
    evaluation, _, _ = pilot.load_frozen_evaluation(root)
    old = pilot.load_jsonl(root / "pilot_modeling" / "teacher_train_accepted.jsonl")
    old_summary = json.loads((root / "pilot_modeling" / "run_summary.json").read_text(encoding="utf-8"))
    if data_hash(root / "pilot_modeling" / "teacher_train_accepted.jsonl") != old_summary["accepted_data_sha256"]:
        raise RuntimeError("The 37 accepted pilot examples changed")
    raw = pilot.load_jsonl(root / "modeling_challenge" / "teacher_train_raw.jsonl")
    review = json.loads((root / "modeling_challenge" / "teacher_train_review.json").read_text(encoding="utf-8"))
    decisions = {item["source_id"]: item for item in review["samples"]}
    permitted = {s["source_id"] for s in challenge["samples"] if s["split"] == "challenge_train"}
    if len(raw) != 12 or {row["source_id"] for row in raw} != permitted or set(decisions) != permitted:
        raise RuntimeError("New teacher outputs do not match the 12 training originals")
    new = []
    for row in raw:
        source_id = row["source_id"]
        decision = decisions[source_id]
        if not decision["accept_for_training"]:
            continue
        label, wrapped = pilot.normalize_singleton_fields(row["raw_output"])
        question = sources[source_id][1]["question"]
        if (label is None or row["request_status"] != "success" or row["truncated"]
                or row["split"] != "challenge_train"
                or row["question_sha256"] != pilot.sha256_bytes(question.encode("utf-8"))):
            raise RuntimeError("An invalid teacher example was accepted")
        new.append({
            "source_dataset": row["source_dataset"], "source_id": source_id, "split": "challenge_train",
            "prompt": [{"role": "system", "content": pilot.SYSTEM_PROMPT}, {"role": "user", "content": question}],
            "completion": [{"role": "assistant", "content": json.dumps(label, ensure_ascii=False, indent=2)}],
            "teacher_model": row["response_model"],
            "teacher_raw_output_sha256": pilot.sha256_bytes(row["raw_output"].encode("utf-8")),
            "format_conversion": {"single_strings_wrapped": wrapped, "canonical_json_serialization": True, "semantic_edit": False},
            "reviewer": "assistant",
        })
    if {r["source_id"] for r in new} != set(config["new_teacher_accepted_ids"]):
        raise RuntimeError("The frozen teacher acceptance decisions changed")
    train = sorted(old + new, key=lambda row: row["source_id"])
    ids = {r["source_id"] for r in train}
    forbidden = {s["source_id"] for s in evaluation["samples"]}
    forbidden |= {i for group in evaluation["original_alias_groups"] for i in group["alias_source_ids"]}
    forbidden |= {s["source_id"] for s in old_selection["samples"] if s["split"] == "pilot_dev"}
    forbidden |= {s["source_id"] for s in challenge["samples"] if s["split"] == "challenge_dev"}
    if len(train) != config["training_examples"] or len(ids) != len(train) or ids & forbidden:
        raise RuntimeError("Training count or independent-original isolation failed")
    for row in train:
        if row["prompt"] != [{"role": "system", "content": pilot.SYSTEM_PROMPT},
                             {"role": "user", "content": sources[row["source_id"]][1]["question"]}]:
            raise RuntimeError("A training prompt contains non-source material")
        if not pilot.inspect_output(row["completion"][0]["content"], "stop")["schema_valid"]:
            raise RuntimeError("A completion violates the fixed four-array schema")
    output = root / "student_training"
    if not output.parent.is_dir() or output.is_symlink():
        raise RuntimeError("Unexpected training output location")
    output.mkdir(exist_ok=True)
    write_once_jsonl(output / "train.jsonl", train)
    dependencies = [CONFIG_FILE, "pilot_modeling/teacher_train_accepted.jsonl",
                    "modeling_challenge/teacher_train_raw.jsonl", "modeling_challenge/teacher_train_review.json",
                    "day1_selection.json", "modeling_challenge_selection.json", "modeling_eval50_selection.json"]
    manifest = {"examples": len(train), "pilot_examples": len(old), "new_examples": len(new),
                "source_ids": sorted(ids), "train_dev_test_overlap": 0,
                "dependency_sha256": {name: data_hash(root / name) for name in dependencies},
                "training_data_sha256": data_hash(output / "train.jsonl"),
                "hyperparameter_selection": "single_predefined_run_not_test_tuned"}
    write_once_json(output / "data_manifest.json", manifest)
    pilot.emit(stage="training_data_frozen", examples=len(train), new_examples=len(new), test_overlap=0)
    return config, train, manifest


def check_frozen_training(root):
    output = root / "student_training"
    manifest = json.loads((output / "data_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["dependency_sha256"].items():
        if data_hash(root / name) != digest:
            raise RuntimeError(f"Frozen dependency changed: {name}")
    if data_hash(output / "train.jsonl") != manifest["training_data_sha256"]:
        raise RuntimeError("Frozen training data changed")
    config = json.loads((root / CONFIG_FILE).read_text(encoding="utf-8"))
    return config, pilot.load_jsonl(output / "train.jsonl"), manifest


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from student_setup import ARTIFACTS, EXPECTED_PACKAGES, artifact_valid, prepare_paths

    prepare_paths()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA/BF16 required")
    for name, version in EXPECTED_PACKAGES.items():
        if importlib.metadata.version(name).split("+")[0] != version:
            raise RuntimeError(f"Unexpected package version: {name}")
    for name, expected in ARTIFACTS.items():
        if not artifact_valid(pilot.MODEL_PATH / name, expected):
            raise RuntimeError(f"Base-checkpoint integrity failed: {name}")
    tokenizer = AutoTokenizer.from_pretrained(pilot.MODEL_PATH, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        pilot.MODEL_PATH, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", local_files_only=True, trust_remote_code=False,
    )
    return model, tokenizer


def adapter_fingerprint(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            digest.update(name.encode("utf-8"))
            digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def tokenized_training_rows(tokenizer, train, max_length):
    processed = []
    lengths = []
    for row in train:
        prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=False, add_generation_prompt=False).rstrip()
        prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        tokens = tokenizer(full, add_special_tokens=False)["input_ids"]
        if not full.startswith(prompt) or tokens[:len(prefix)] != prefix or not 0 < len(prefix) < len(tokens) <= max_length:
            raise RuntimeError("Training token alignment or sequence budget failed")
        processed.append({"prompt": prompt, "completion": full[len(prompt):]})
        lengths.append(len(tokens))
    return processed, lengths


def train_once(root):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    config, train, manifest = check_frozen_training(root)
    output = root / "student_training"
    with (output / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "training_attempt.json").exists() or (output / "training_result.json").exists():
            raise RuntimeError("This fixed-budget training attempt already exists; do not automatically retrain")
        set_seed(config["seed"])
        base, tokenizer = load_base()
        processed, lengths = tokenized_training_rows(tokenizer, train, config["max_length"])
        lora = config["lora"]
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **lora))
        if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
            raise RuntimeError("A base-model parameter became trainable")
        model.config.use_cache = False
        model.enable_input_require_grads()
        before = adapter_fingerprint(model)
        trainer_args = SFTConfig(
            output_dir=str(output / "trainer"), num_train_epochs=config["epochs"],
            learning_rate=config["learning_rate"], per_device_train_batch_size=config["per_device_train_batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"], max_length=config["max_length"],
            completion_only_loss=True, packing=False, bf16=True, fp16=False,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            optim=config["optimizer"], weight_decay=config["weight_decay"], warmup_ratio=config["warmup_ratio"],
            lr_scheduler_type=config["lr_scheduler_type"], max_grad_norm=config["max_grad_norm"],
            save_strategy="no", eval_strategy="no", report_to="none", logging_strategy="steps", logging_steps=1,
            disable_tqdm=True, seed=config["seed"], data_seed=config["seed"], dataloader_num_workers=0,
            dataloader_pin_memory=True, remove_unused_columns=True,
        )
        started = time.monotonic()
        events_path = output / "training_events.jsonl"

        class AuditCallback(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                values = {k: float(v) for k, v in (logs or {}).items() if isinstance(v, (float, int))}
                if any(not math.isfinite(v) for v in values.values()):
                    raise RuntimeError("Non-finite training telemetry")
                pilot.append_jsonl(events_path, {"step": state.global_step, "epoch": state.epoch, **values})

            def on_step_end(self, args, state, control, **kwargs):
                if time.monotonic() - started > config["wall_time_limit_seconds"]:
                    raise RuntimeError("The predefined training wall-time budget was exceeded")

        trainer = SFTTrainer(model=model, processing_class=tokenizer,
                             train_dataset=Dataset.from_list(processed), args=trainer_args,
                             callbacks=[AuditCallback()])
        reference = {}
        for item in processed:
            full_ids = tokenizer(item["prompt"] + item["completion"], add_special_tokens=False)["input_ids"]
            prefix_ids = tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]
            reference[tuple(full_ids)] = [-100] * len(prefix_ids) + full_ids[len(prefix_ids):]
        checked = 0
        for probe in trainer.get_train_dataloader():
            ids = tuple(probe["input_ids"][0].tolist())
            if ids not in reference or probe["labels"][0].tolist() != reference[ids]:
                raise RuntimeError("TRL tokens or completion-only loss mask changed the supervised example")
            checked += 1
        if checked != len(train):
            raise RuntimeError("The dataloader did not cover every supervised original")
        write_once_json(output / "tokenization_check.json", {"examples": len(train), "maximum_tokens": max(lengths),
                                                           "minimum_tokens": min(lengths), "max_length": config["max_length"],
                                                           "completion_mask_verified": True})
        pilot.create_json(output / "training_attempt.json", {"created_at_utc": pilot.utc_now(),
                          "config_sha256": data_hash(root / CONFIG_FILE), "data_sha256": manifest["training_data_sha256"],
                          "before_adapter_fingerprint": before, "gpu": torch.cuda.get_device_name(0)})
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        result = trainer.train()
        torch.cuda.synchronize()
        after = adapter_fingerprint(model)
        if trainer.state.global_step <= 0 or before == after or not math.isfinite(result.training_loss):
            raise RuntimeError("No finite parameter-updating training was demonstrated")
        model.config.use_cache = True
        model.eval()
        adapter = output / "adapter"
        if adapter.exists():
            raise RuntimeError("The final adapter path already exists")
        model.save_pretrained(adapter, safe_serialization=True)
        adapter_files = {p.name: data_hash(p) for p in adapter.iterdir() if p.is_file() and p.suffix in {".json", ".safetensors"}}
        pilot.create_json(output / "training_result.json", {
            "model_id": pilot.MODEL_ID, "source_ids": sorted(r["source_id"] for r in train),
            "examples": len(train), "optimizer_steps": trainer.state.global_step,
            "epochs_completed": trainer.state.epoch, "training_loss": result.training_loss,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 4),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "before_adapter_fingerprint": before, "after_adapter_fingerprint": after,
            "adapter_weights_changed": True, "base_weights_updated": False,
            "config_sha256": data_hash(root / CONFIG_FILE), "training_data_sha256": manifest["training_data_sha256"],
            "adapter_path": str(adapter), "adapter_files_sha256": adapter_files,
            "checkpoint_policy": "final_only_no_test_selection",
        })
        pilot.emit(stage="lora_training_complete", steps=trainer.state.global_step,
                   epochs=trainer.state.epoch, examples=len(train), adapter=str(adapter))


def load_final_adapter(root):
    from peft import PeftModel

    result = json.loads((root / "student_training" / "training_result.json").read_text(encoding="utf-8"))
    adapter = root / "student_training" / "adapter"
    for name, digest in result["adapter_files_sha256"].items():
        if data_hash(adapter / name) != digest:
            raise RuntimeError("The locked final adapter changed")
    base, tokenizer = load_base()
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False, local_files_only=True)
    model.eval()
    model.config.use_cache = True
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("The evaluation adapter is not frozen")
    return model, tokenizer, result


def reload_check(root):
    import torch

    check_frozen_training(root)
    output = root / "student_training"
    if (output / "reload_check.json").exists():
        raise RuntimeError("Reload verification already saved")
    model, tokenizer, result = load_final_adapter(root)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": "Reply with exactly READY."}],
                                          tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        tokens = model.generate(**inputs, max_new_tokens=16, do_sample=False,
                                temperature=None, top_p=None, top_k=None,
                                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    response = tokenizer.decode(tokens[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    if not response.strip():
        raise RuntimeError("The reloaded adapter returned an empty response")
    pilot.create_json(output / "reload_check.json", {"passed": True, "response": response,
                      "adapter_files_verified": len(result["adapter_files_sha256"]), "optimizer_steps": result["optimizer_steps"],
                      "gpu": torch.cuda.get_device_name(0), "parameters_updated_during_check": False})
    pilot.emit(stage="adapter_reload_verified", response=response)


def evaluate_after_once(root):
    import torch

    check_frozen_training(root)
    output = root / "modeling_eval50"
    if (output / "student_after_raw.jsonl").exists() or (output / "after_attempt.json").exists():
        raise RuntimeError("The after-training generation attempt already exists; do not rerun saved test outputs")
    if not json.loads((root / "student_training" / "reload_check.json").read_text())["passed"]:
        raise RuntimeError("Final adapter reload was not verified")
    manifest, records, _ = pilot.load_frozen_evaluation(root)
    before = json.loads((output / "before_config.json").read_text())["configuration"]
    if before["system_prompt"] != pilot.SYSTEM_PROMPT or before["student"]["max_new_tokens"] != pilot.MAX_OUTPUT_TOKENS:
        raise RuntimeError("The original evaluation settings changed")
    torch.manual_seed(before["student"]["seed"])
    model, tokenizer, training = load_final_adapter(root)
    config = {"created_at_utc": pilot.utc_now(), "condition": "student_distilled", "student": before["student"],
              "system_prompt": pilot.SYSTEM_PROMPT, "adapter_files_sha256": training["adapter_files_sha256"],
              "training_result_sha256": data_hash(root / "student_training" / "training_result.json"),
              "questions_sha256": manifest["questions_sha256"], "selection_sha256": data_hash(root / "modeling_eval50_selection.json"),
              "gpu": torch.cuda.get_device_name(0), "test_driven_checkpoint_selection": False}
    pilot.create_json(output / "after_config.json", config)
    config_hash = data_hash(output / "after_config.json")
    pilot.create_json(output / "after_attempt.json", {"created_at_utc": pilot.utc_now(), "configuration_sha256": config_hash})
    rows = []
    for record in records:
        pilot.append_jsonl(output / "after_events.jsonl", {"event": "sample_started", "source_id": record["source_id"], "created_at_utc": pilot.utc_now()})
        row = pilot.generate_student_record(model, tokenizer, record, manifest, record["question"])
        row.update(condition="student_distilled", task_specific_adapter=training["adapter_path"],
                   parameters_updated_during_evaluation=False, after_configuration_sha256=config_hash)
        pilot.append_jsonl(output / "student_after_raw.jsonl", row)
        rows.append(row)
        pilot.append_jsonl(output / "after_events.jsonl", {"event": "sample_finished", "source_id": record["source_id"], "created_at_utc": pilot.utc_now()})
        pilot.emit(stage="after_generated", source_id=record["source_id"], completed=len(rows), total=50,
                   schema_valid=row["schema_valid"], truncated=row["truncated"])
    pilot.create_json(output / "after_summary.json", {"samples": len(rows), "successful_generations": len(rows),
                      "strict_schema_valid": sum(r["schema_valid"] for r in rows), "truncated": sum(r["truncated"] for r in rows),
                      "prompt_tokens": sum(r["prompt_tokens"] for r in rows), "completion_tokens": sum(r["completion_tokens"] for r in rows),
                      "generation_seconds_excluding_load": round(sum(r["elapsed_seconds"] for r in rows), 4),
                      "peak_allocated_gib": max(r["peak_allocated_gib"] for r in rows), "semantic_accuracy": None,
                      "raw_outputs_sha256": data_hash(output / "student_after_raw.jsonl"), "after_config_sha256": config_hash,
                      "parameters_updated_during_evaluation": False})


BASE_KL_DIRECTORY = "student_training_v2"
BASE_KL_SALT = "sg-distill-v2-20261129"
BASE_KL_WEIGHT = 0.01
BASE_KL_IMPLEMENTATION_FILES = ("student_train.py", "modeling_pilot.py", "student_setup.py",
                                "requirements-student.txt", "test_student_train.py")


def create_base_kl_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def base_kl_directory(root):
    root = Path(root).resolve()
    output = root / BASE_KL_DIRECTORY
    if not root.is_dir() or output.is_symlink() or (output.exists() and not output.is_dir()):
        raise RuntimeError("Unexpected isolated experiment location")
    return output


def recorded_source_ids(value):
    ids = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if "source_id" in key or key == "lower_priority_candidates":
                if isinstance(item, int) and not isinstance(item, bool):
                    ids.add(item)
                elif isinstance(item, list):
                    ids.update(i for i in item if isinstance(i, int) and not isinstance(i, bool))
            ids.update(recorded_source_ids(item))
    elif isinstance(value, list):
        for item in value:
            ids.update(recorded_source_ids(item))
    return ids


def base_kl_candidates(root):
    root = Path(root)
    source_file = "ContextMATH/data/MATH-500/SG.jsonl"
    source_rows = pilot.load_jsonl(root / source_file)
    sources = {row["id"]: (line, row) for line, row in enumerate(source_rows, 1)}
    if len(sources) != len(source_rows):
        raise RuntimeError("Duplicate SG source identifiers")
    selection_files = ["day1_selection.json", "modeling_challenge_selection.json",
                       "modeling_compositional_selection.json", "modeling_eval50_selection.json"]
    files = {root / name for name in selection_files} | {root / CONFIG_FILE}
    for directory in ["pilot_modeling", "modeling_challenge", "modeling_compositional",
                      "modeling_eval50", "downstream_eval50", "student_training"]:
        for pattern in ["*.json", "*.jsonl"]:
            files.update((root / directory).glob(pattern))
    files.update((root / "student_training" / "adapter").glob("*.json"))
    files.update((root / "student_training" / "adapter").glob("*.safetensors"))
    excluded = set()
    for path in sorted(files):
        if path.suffix == ".json":
            excluded.update(recorded_source_ids(json.loads(path.read_text(encoding="utf-8"))))
        elif path.suffix == ".jsonl":
            excluded.update(recorded_source_ids(pilot.load_jsonl(path)))
    groups = {}
    for source_id, (_, row) in sources.items():
        key = " ".join(row["ori_question"].split())
        groups.setdefault(key, []).append(source_id)
    for group in groups.values():
        if excluded.intersection(group):
            excluded.update(group)
        elif len(group) > 1:
            excluded.update(sorted(group)[1:])
    candidates = sorted(set(sources) - excluded,
                        key=lambda i: (hashlib.sha256(f"{BASE_KL_SALT}:{i}".encode()).hexdigest(), i))
    return sources, candidates, sorted(excluded & set(sources)), files, source_file


def freeze_base_kl_experiment(root, heldout_size=80):
    output = base_kl_directory(root)
    if (output / "protocol.json").exists():
        raise RuntimeError("The new experiment protocol is already frozen; do not replace it")
    config, train, _ = check_frozen_training(root)
    sources, candidates, excluded, files, source_file = base_kl_candidates(root)
    if not 0 < heldout_size <= len(candidates):
        raise RuntimeError("Not enough recorded-unexposed candidates for the requested holdout")
    selections = [json.loads((Path(root) / name).read_text(encoding="utf-8"))
                  for name in ["day1_selection.json", "modeling_challenge_selection.json"]]
    dev_ids = sorted(s["source_id"] for selection in selections for s in selection["samples"]
                     if s["split"].endswith("_dev"))
    training_keys = ["model_id", "seed", "epochs", "learning_rate", "per_device_train_batch_size",
                     "gradient_accumulation_steps", "max_length", "bf16", "gradient_checkpointing",
                     "gradient_checkpointing_use_reentrant", "lora", "completion_only_loss", "packing",
                     "optimizer", "weight_decay", "warmup_ratio", "lr_scheduler_type", "max_grad_norm",
                     "save_strategy", "wall_time_limit_seconds"]
    protocol = {
        "schema_version": 1, "run_name": "student_base_kl_v2", "created_at_utc": pilot.utc_now(),
        "source_dataset": "ContextMATH/MATH-500/SG", "source_file": source_file,
        "source_sha256": data_hash(Path(root) / source_file), "selection_salt": BASE_KL_SALT,
        "candidate_order": candidates, "initial_heldout_ids": candidates[:heldout_size],
        "reserve_ids": candidates[heldout_size:], "heldout_target": heldout_size,
        "excluded_source_ids": excluded, "training_ids": sorted(row["source_id"] for row in train),
        "development_ids": dev_ids, "training_examples": len(train),
        "training": {key: config[key] for key in training_keys},
        "generation": config["evaluation_generation"], "system_prompt": pilot.SYSTEM_PROMPT,
        "kl": {"weight": BASE_KL_WEIGHT, "direction": "student_to_frozen_base", "chunk_tokens": 64,
               "completion_only": True, "reference_eval": True, "reference_no_grad": True},
        "conditions": ["base", "saved_sft", "base_kl"],
        "checkpoint_policy": "fixed_final_only_no_checkpoint_or_seed_selection",
        "legacy_artifact_sha256": {path.relative_to(Path(root)).as_posix(): data_hash(path)
                                   for path in sorted(files)},
        "holdout_policy": "Review equivalence and completeness only; reject uncertain pairs, then backfill in frozen order. No model outputs or difficulty-based selection.",
        "training_gate": "Final quality-reviewed holdout must be sealed before any new training.",
        "research_boundary": "Keep the 44 supervision texts, prompt, optimizer budget and decoder unchanged. Never use exposed eval50 to tune parameters, create labels, or choose checkpoints. Do not rerun saved SFT.",
        "interpretation": "Base KL is a predeclared intervention, not a proven cure. Public MATH-500 pretraining exposure and independent human gold are unknown.",
    }
    output.mkdir(exist_ok=True)
    create_base_kl_json(output / "protocol.json", protocol)
    pilot.emit(stage="new_experiment_candidates_frozen", candidates=len(candidates),
               initial_heldout=heldout_size, training_examples=len(train), new_training_performed=False)
    return protocol


def check_base_kl_protocol(root):
    output = base_kl_directory(root)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    expected_kl = {"weight": BASE_KL_WEIGHT, "direction": "student_to_frozen_base", "chunk_tokens": 64,
                   "completion_only": True, "reference_eval": True, "reference_no_grad": True}
    if protocol["selection_salt"] != BASE_KL_SALT or protocol["kl"] != expected_kl:
        raise RuntimeError("The predeclared selection or KL intervention changed")
    if (protocol["system_prompt"] != pilot.SYSTEM_PROMPT or protocol["training"]["model_id"] != pilot.MODEL_ID
            or protocol["source_file"] != "ContextMATH/data/MATH-500/SG.jsonl"):
        raise RuntimeError("The unchanged modeling prompt, model or source was modified")
    size = protocol["heldout_target"]
    if (not isinstance(size, int) or isinstance(size, bool) or not 0 < size <= len(protocol["candidate_order"])
            or protocol["initial_heldout_ids"] != protocol["candidate_order"][:size]
            or protocol["reserve_ids"] != protocol["candidate_order"][size:]):
        raise RuntimeError("The initial holdout and reserve no longer match the frozen order")
    if data_hash(Path(root) / protocol["source_file"]) != protocol["source_sha256"]:
        raise RuntimeError("The frozen SG source changed")
    for name, digest in protocol["legacy_artifact_sha256"].items():
        if data_hash(Path(root) / name) != digest:
            raise RuntimeError(f"Protected historical artifact changed: {name}")
    config, train, _ = check_frozen_training(root)
    if any(config[key] != value for key, value in protocol["training"].items()):
        raise RuntimeError("The matched training budget changed")
    expected_generation = {"max_new_tokens": pilot.MAX_OUTPUT_TOKENS, "max_total_tokens": 4096,
                           "decoding": "greedy", "temperature": None, "top_p": None, "top_k": None}
    if config["evaluation_generation"] != protocol["generation"] or protocol["generation"] != expected_generation:
        raise RuntimeError("The matched generation budget changed or no longer matches the implementation")
    if sorted(row["source_id"] for row in train) != protocol["training_ids"]:
        raise RuntimeError("The fixed supervision originals changed")
    _, candidates, excluded, _, _ = base_kl_candidates(root)
    if candidates != protocol["candidate_order"] or excluded != protocol["excluded_source_ids"]:
        raise RuntimeError("The frozen candidate order or exclusion ledger changed")
    if set(protocol["candidate_order"]) & (set(protocol["training_ids"]) | set(protocol["development_ids"])):
        raise RuntimeError("New holdout overlaps historical training or development originals")
    return protocol, train


def quality_reviewed_holdout(root, protocol):
    output = base_kl_directory(root)
    review = json.loads((output / "holdout_quality_review.json").read_text(encoding="utf-8"))
    if review["protocol_sha256"] != data_hash(output / "protocol.json"):
        raise RuntimeError("Quality review does not match the frozen protocol")
    if review.get("model_outputs_used") is not False:
        raise RuntimeError("Holdout quality review must not use model predictions")
    if review.get("final_answers_used") is not False or review.get("difficulty_used_for_selection") is not False:
        raise RuntimeError("Holdout selection must not use final answers or difficulty ranking")
    if set(review.get("source_fields_used", [])) != {"question", "ori_question"}:
        raise RuntimeError("Quality review may read only the scenario and original question")
    overrides = review.get("lead_review_overrides", [])
    if not isinstance(overrides, list) or len(set(overrides)) != len(overrides) or not set(overrides) <= set(protocol["candidate_order"]):
        raise RuntimeError("Quality review overrides do not match the frozen candidate originals")
    decisions = {row["source_id"]: row for row in review["samples"]}
    if len(decisions) != len(review["samples"]) or set(decisions) != set(protocol["candidate_order"]):
        raise RuntimeError("Quality review must cover every frozen candidate exactly once")
    if any(row["decision"] not in {"accept", "reject", "uncertain"} or not row.get("reason")
           for row in decisions.values()):
        raise RuntimeError("Incomplete holdout quality decision")
    accepted = [i for i in protocol["candidate_order"] if decisions[i]["decision"] == "accept"]
    if len(accepted) < protocol["heldout_target"]:
        raise RuntimeError("Not enough equivalent, complete holdout questions; do not lower the target after review")
    return accepted[:protocol["heldout_target"]], review


def seal_base_kl_holdout(root):
    protocol, _ = check_base_kl_protocol(root)
    output = base_kl_directory(root)
    if (output / "heldout.json").exists():
        raise RuntimeError("The new holdout is already sealed; do not replace it")
    ids, _ = quality_reviewed_holdout(root, protocol)
    sources, _, _, _, _ = base_kl_candidates(root)
    samples = []
    for source_id in ids:
        line, source = sources[source_id]
        samples.append({"source_id": source_id, "source_line": line, "split": "fresh_holdout",
                        "question": source["question"],
                        "question_sha256": pilot.sha256_bytes(source["question"].encode("utf-8"))})
    heldout = {"schema_version": 1, "source_dataset": protocol["source_dataset"],
               "protocol_sha256": data_hash(output / "protocol.json"),
               "quality_review_sha256": data_hash(output / "holdout_quality_review.json"),
               "source_sha256": protocol["source_sha256"], "samples": samples,
               "independent_human_gold": False, "model_outputs_used_for_selection": False,
               "selection_policy": "First accepted originals in the frozen candidate order; no difficulty or model-error selection."}
    create_base_kl_json(output / "heldout.json", heldout)
    pilot.emit(stage="new_holdout_sealed", samples=len(samples), new_training_performed=False)
    return heldout


def check_base_kl_holdout(root, protocol):
    output = base_kl_directory(root)
    path = output / "heldout.json"
    if not path.is_file():
        raise RuntimeError("Seal the quality-reviewed new holdout before training or evaluation")
    heldout = json.loads(path.read_text(encoding="utf-8"))
    if (heldout["protocol_sha256"] != data_hash(output / "protocol.json")
            or heldout["quality_review_sha256"] != data_hash(output / "holdout_quality_review.json")
            or heldout["source_sha256"] != protocol["source_sha256"]):
        raise RuntimeError("The sealed holdout dependencies changed")
    ids, _ = quality_reviewed_holdout(root, protocol)
    samples = heldout["samples"]
    if [row["source_id"] for row in samples] != ids:
        raise RuntimeError("The sealed holdout originals or order changed")
    sources, _, _, _, _ = base_kl_candidates(root)
    for row in samples:
        line, source = sources[row["source_id"]]
        expected = {"source_id": row["source_id"], "source_line": line, "split": "fresh_holdout",
                    "question": source["question"],
                    "question_sha256": pilot.sha256_bytes(source["question"].encode("utf-8"))}
        if row != expected or set(row) & {"answer", "ori_question", "model_output"}:
            raise RuntimeError("Holdout input is not the untouched, answer-free SG question")
    return heldout


def lock_base_kl_implementation(root):
    protocol, _ = check_base_kl_protocol(root)
    check_base_kl_holdout(root, protocol)
    output = base_kl_directory(root)
    if (output / "implementation_manifest.json").exists():
        raise RuntimeError("The implementation is already locked; do not replace its manifest")
    if ((output / "experiment_started.json").exists() or any((output / "modeling_eval80").glob("*"))
            or any((output / "base_kl_seed42" / name).exists()
                   for name in ["training_attempt.json", "training_result.json", "adapter"])):
        raise RuntimeError("Lock the implementation before any new training or test attempt")
    manifest = {"schema_version": 1, "created_at_utc": pilot.utc_now(),
                "protocol_sha256": data_hash(output / "protocol.json"),
                "heldout_sha256": data_hash(output / "heldout.json"),
                "quality_review_sha256": data_hash(output / "holdout_quality_review.json"),
                "files_sha256": {name: data_hash(Path(root) / name) for name in BASE_KL_IMPLEMENTATION_FILES},
                "training_or_test_outputs_seen": False, "gpu_integration_verified": False,
                "transfer_policy": "Preserve artifact bytes during upload; do not normalize frozen CRLF/LF files."}
    if (manifest["files_sha256"]["student_train.py"] != data_hash(Path(__file__))
            or manifest["files_sha256"]["modeling_pilot.py"] != data_hash(Path(pilot.__file__))):
        raise RuntimeError("Loaded training modules differ from the experiment implementation")
    create_base_kl_json(output / "implementation_manifest.json", manifest)
    pilot.emit(stage="base_kl_implementation_locked", files=len(manifest["files_sha256"]), training_performed=False)
    return manifest


def check_base_kl_implementation(root):
    output = base_kl_directory(root)
    path = output / "implementation_manifest.json"
    if not path.is_file():
        raise RuntimeError("Lock the verified implementation before starting the new training")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for field, name in [("protocol_sha256", "protocol.json"), ("heldout_sha256", "heldout.json"),
                        ("quality_review_sha256", "holdout_quality_review.json")]:
        if manifest[field] != data_hash(output / name):
            raise RuntimeError("The implementation lock no longer matches the frozen data")
    if set(manifest["files_sha256"]) != set(BASE_KL_IMPLEMENTATION_FILES):
        raise RuntimeError("The locked implementation file set changed")
    for name, digest in manifest["files_sha256"].items():
        if data_hash(Path(root) / name) != digest:
            raise RuntimeError(f"Locked implementation changed: {name}")
    if (manifest["files_sha256"]["student_train.py"] != data_hash(Path(__file__))
            or manifest["files_sha256"]["modeling_pilot.py"] != data_hash(Path(pilot.__file__))):
        raise RuntimeError("Loaded training modules differ from the locked implementation")
    return manifest


def check_saved_base_kl_evaluations(root, protocol, heldout):
    output = base_kl_directory(root) / "modeling_eval80"
    expected_ids = [row["source_id"] for row in heldout["samples"]]
    question_hashes = {row["source_id"]: row["question_sha256"] for row in heldout["samples"]}
    completed = []
    for condition in protocol["conditions"]:
        paths = {kind: output / f"{condition}_{kind}" for kind in ["attempt.json", "raw.jsonl", "summary.json"]}
        if not any(path.exists() for path in paths.values()):
            continue
        if not all(path.is_file() for path in paths.values()):
            raise RuntimeError("Incomplete new evaluation attempt; preserve it and request review, do not regenerate")
        summary = json.loads(paths["summary.json"].read_text(encoding="utf-8"))
        if summary["raw_outputs_sha256"] != data_hash(paths["raw.jsonl"]):
            raise RuntimeError("Saved new evaluation output hash changed")
        rows = pilot.load_jsonl(paths["raw.jsonl"])
        if [row["source_id"] for row in rows] != expected_ids or summary["samples"] != len(expected_ids):
            raise RuntimeError("Saved new evaluation originals or sample count changed")
        for row in rows:
            if (row["condition"] != condition or row["request_status"] != "success"
                    or row["question_sha256"] != question_hashes[row["source_id"]]
                    or row["prompt_sha256"] != pilot.sha256_bytes(pilot.SYSTEM_PROMPT.encode("utf-8"))
                    or not isinstance(row.get("raw_output"), str)):
                raise RuntimeError("Saved new evaluation inputs or condition changed")
        attempt = json.loads(paths["attempt.json"].read_text(encoding="utf-8"))
        parent = base_kl_directory(root)
        if (attempt["protocol_sha256"] != data_hash(parent / "protocol.json")
                or attempt["heldout_sha256"] != data_hash(parent / "heldout.json")
                or attempt["training_result_sha256"] != data_hash(parent / "base_kl_seed42" / "training_result.json")
                or attempt["generation"] != protocol["generation"]):
            raise RuntimeError("Saved new evaluation configuration changed")
        completed.append(condition)
    return completed


def masked_completion_kl(student_logits, reference_logits, labels, num_items_in_batch=None, chunk_tokens=64):
    import torch
    import torch.nn.functional as functional

    if (student_logits.ndim != 3 or student_logits.shape != reference_logits.shape
            or labels.shape != student_logits.shape[:2] or chunk_tokens < 1):
        raise ValueError("KL logits, labels or chunk size are inconsistent")
    positions = (labels[:, 1:] != -100).nonzero(as_tuple=False)
    if not len(positions):
        raise ValueError("No supervised completion tokens for KL")
    denominator = len(positions) if num_items_in_batch is None else num_items_in_batch
    denominator = torch.as_tensor(denominator, device=student_logits.device, dtype=torch.float32)
    if denominator.numel() != 1 or not torch.isfinite(denominator) or denominator <= 0:
        raise ValueError("Invalid KL normalization denominator")
    reference_logits = reference_logits.detach()
    total = student_logits.new_zeros((), dtype=torch.float32)
    for start in range(0, len(positions), chunk_tokens):
        batch, token = positions[start:start + chunk_tokens].unbind(dim=1)
        log_student = functional.log_softmax(student_logits[batch, token].float(), dim=-1)
        log_reference = functional.log_softmax(reference_logits[batch, token].float(), dim=-1)
        total = total + functional.kl_div(log_reference, log_student, reduction="sum", log_target=True)
    return total / denominator


def frozen_base_logits(model, inputs):
    import torch

    if not callable(getattr(model, "disable_adapter", None)):
        raise RuntimeError("A frozen base reference requires a PEFT disable_adapter context")
    was_training = model.training
    reference_inputs = {key: value for key, value in inputs.items() if key != "labels"}
    reference_inputs["use_cache"] = False
    try:
        model.eval()
        with model.disable_adapter(), torch.no_grad():
            logits = model(**reference_inputs).logits.detach()
    finally:
        model.train(was_training)
    return logits


def base_anchored_loss(model, inputs, compute_sft_loss, kl_weight,
                       num_items_in_batch=None, chunk_tokens=64):
    if not math.isfinite(kl_weight) or kl_weight < 0:
        raise ValueError("KL weight must be finite and nonnegative")
    labels = inputs["labels"]
    reference = frozen_base_logits(model, inputs) if kl_weight else None
    ce_loss, outputs = compute_sft_loss(model, dict(inputs), return_outputs=True,
                                       num_items_in_batch=num_items_in_batch)
    if reference is None:
        return ce_loss, outputs, {"cross_entropy": float(ce_loss.detach()), "base_kl": 0.0}
    kl_loss = masked_completion_kl(outputs.logits, reference, labels, num_items_in_batch, chunk_tokens)
    loss = ce_loss + kl_weight * kl_loss
    if not math.isfinite(float(loss.detach())):
        raise RuntimeError("Non-finite anchored training loss")
    components = {"cross_entropy": float(ce_loss.detach()), "base_kl": float(kl_loss.detach())}
    return loss, outputs, components


def train_base_kl_once(root):
    protocol, train = check_base_kl_protocol(root)
    check_base_kl_holdout(root, protocol)
    parent = base_kl_directory(root)
    output = parent / "base_kl_seed42"
    if (output.is_symlink() or (parent / "experiment_started.json").exists()
            or any((output / name).exists() for name in ["training_attempt.json", "training_result.json", "adapter"])):
        raise RuntimeError("The isolated KL training attempt already exists; do not rerun it")
    if any((parent / "modeling_eval80").glob("*")):
        raise RuntimeError("New test records already exist; never retrain after opening the holdout")
    check_base_kl_implementation(root)
    if sys.platform != "linux" or fcntl is None:
        raise RuntimeError("Run GPU training on the authorized Linux instance")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    config = protocol["training"]
    output.mkdir(exist_ok=True)
    with (output / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "training_attempt.json").exists() or (output / "training_result.json").exists():
            raise RuntimeError("The isolated KL training attempt already exists")
        set_seed(config["seed"])
        base, tokenizer = load_base()
        processed, lengths = tokenized_training_rows(tokenizer, train, config["max_length"])
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **config["lora"]))
        if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
            raise RuntimeError("A base-model parameter became trainable")
        model.config.use_cache = False
        model.enable_input_require_grads()
        before = adapter_fingerprint(model)

        class BaseAnchoredTrainer(SFTTrainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                loss, outputs, components = base_anchored_loss(
                    model, inputs, super().compute_loss, protocol["kl"]["weight"],
                    num_items_in_batch, protocol["kl"]["chunk_tokens"])
                self.loss_components = components
                return (loss, outputs) if return_outputs else loss

        class AuditCallback(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                values = {key: float(value) for key, value in (logs or {}).items()
                          if isinstance(value, (float, int))}
                for key, value in getattr(trainer, "loss_components", {}).items():
                    values[f"{key}_last_microbatch"] = value
                if any(not math.isfinite(value) for value in values.values()):
                    raise RuntimeError("Non-finite KL training telemetry")
                pilot.append_jsonl(output / "training_events.jsonl", {"step": state.global_step,
                                   "epoch": state.epoch, **values})

            def on_step_end(self, args, state, control, **kwargs):
                if time.monotonic() - started > config["wall_time_limit_seconds"]:
                    raise RuntimeError("The predefined KL training wall-time budget was exceeded")

        args = SFTConfig(
            output_dir=str(output / "trainer"), num_train_epochs=config["epochs"],
            learning_rate=config["learning_rate"], per_device_train_batch_size=config["per_device_train_batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"], max_length=config["max_length"],
            completion_only_loss=config["completion_only_loss"], packing=config["packing"], bf16=config["bf16"], fp16=False,
            gradient_checkpointing=config["gradient_checkpointing"],
            gradient_checkpointing_kwargs={"use_reentrant": config["gradient_checkpointing_use_reentrant"]},
            optim=config["optimizer"], weight_decay=config["weight_decay"], warmup_ratio=config["warmup_ratio"],
            lr_scheduler_type=config["lr_scheduler_type"], max_grad_norm=config["max_grad_norm"],
            save_strategy=config["save_strategy"], eval_strategy="no", report_to="none", logging_strategy="steps", logging_steps=1,
            disable_tqdm=True, seed=config["seed"], data_seed=config["seed"], dataloader_num_workers=0,
            dataloader_pin_memory=True, remove_unused_columns=True,
        )
        trainer = BaseAnchoredTrainer(model=model, processing_class=tokenizer,
                                     train_dataset=Dataset.from_list(processed), args=args,
                                     callbacks=[AuditCallback()])
        reference_masks = {}
        for item in processed:
            full_ids = tokenizer(item["prompt"] + item["completion"], add_special_tokens=False)["input_ids"]
            prefix_ids = tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]
            reference_masks[tuple(full_ids)] = [-100] * len(prefix_ids) + full_ids[len(prefix_ids):]
        checked = 0
        for probe in trainer.get_train_dataloader():
            ids = tuple(probe["input_ids"][0].tolist())
            if ids not in reference_masks or probe["labels"][0].tolist() != reference_masks[ids]:
                raise RuntimeError("The unchanged completion-only supervision mask was not retained")
            checked += 1
        if checked != len(train):
            raise RuntimeError("The KL dataloader did not cover every supervised original")
        write_once_json(output / "tokenization_check.json", {"examples": len(train), "maximum_tokens": max(lengths),
                        "minimum_tokens": min(lengths), "completion_mask_verified": True, "kl_uses_same_mask": True})
        attempt = {"created_at_utc": pilot.utc_now(), "protocol_sha256": data_hash(output.parent / "protocol.json"),
                   "heldout_sha256": data_hash(output.parent / "heldout.json"),
                   "implementation_manifest_sha256": data_hash(output.parent / "implementation_manifest.json"),
                   "training_data_sha256": data_hash(Path(root) / "student_training" / "train.jsonl"),
                   "before_adapter_fingerprint": before, "gpu": torch.cuda.get_device_name(0)}
        create_base_kl_json(output.parent / "experiment_started.json", attempt)
        create_base_kl_json(output / "training_attempt.json", attempt)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        result = trainer.train()
        torch.cuda.synchronize()
        after = adapter_fingerprint(model)
        effective_batch = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
        expected_steps = math.ceil(len(train) / effective_batch) * config["epochs"]
        if trainer.state.global_step != expected_steps or before == after or not math.isfinite(result.training_loss):
            raise RuntimeError("No finite, fixed-budget KL parameter update was demonstrated")
        model.config.use_cache = True
        model.eval()
        adapter = output / "adapter"
        if adapter.exists():
            raise RuntimeError("The isolated final adapter already exists")
        model.save_pretrained(adapter, safe_serialization=True)
        adapter_files = {p.name: data_hash(p) for p in adapter.iterdir()
                         if p.is_file() and p.suffix in {".json", ".safetensors"}}
        pilot.create_json(output / "training_result.json", {
            **attempt, "run_name": protocol["run_name"], "model_id": pilot.MODEL_ID,
            "source_ids": protocol["training_ids"], "examples": len(train), "seed": config["seed"],
            "optimizer_steps": trainer.state.global_step, "epochs_completed": trainer.state.epoch,
            "training_loss_including_kl": result.training_loss,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 4),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "after_adapter_fingerprint": after, "adapter_weights_changed": True, "base_weights_updated": False,
            "adapter_path": str(adapter), "adapter_files_sha256": adapter_files,
            "kl": protocol["kl"], "implementation_sha256": data_hash(Path(__file__)),
            "checkpoint_policy": protocol["checkpoint_policy"], "old_training_rerun": False,
        })
        check_base_kl_protocol(root)
        check_base_kl_implementation(root)
        pilot.emit(stage="base_kl_training_complete", steps=trainer.state.global_step, examples=len(train))


def check_base_kl_result(root, protocol):
    output = base_kl_directory(root)
    result_path = output / "base_kl_seed42" / "training_result.json"
    if not result_path.is_file():
        raise RuntimeError("Finish and freeze the new adapter before opening any new test condition")
    check_base_kl_implementation(root)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if (result["protocol_sha256"] != data_hash(output / "protocol.json")
            or result["heldout_sha256"] != data_hash(output / "heldout.json")
            or result["implementation_manifest_sha256"] != data_hash(output / "implementation_manifest.json")
            or result["implementation_sha256"] != data_hash(Path(__file__))):
        raise RuntimeError("The new training, holdout or implementation changed after the run")
    adapter = output / "base_kl_seed42" / "adapter"
    for name, digest in result["adapter_files_sha256"].items():
        if data_hash(adapter / name) != digest:
            raise RuntimeError("The isolated final adapter changed")
    if result["source_ids"] != protocol["training_ids"] or result["kl"] != protocol["kl"]:
        raise RuntimeError("The trained run does not match the frozen intervention")
    return result


def evaluate_base_kl_once(root, condition):
    if condition not in {"base", "saved_sft", "base_kl"}:
        raise ValueError("Unknown predeclared evaluation condition")
    protocol, _ = check_base_kl_protocol(root)
    heldout = check_base_kl_holdout(root, protocol)
    training = check_base_kl_result(root, protocol)
    output = base_kl_directory(root) / "modeling_eval80"
    if output.is_symlink() or any((output / f"{condition}_{name}").exists()
                                 for name in ["attempt.json", "raw.jsonl", "summary.json"]):
        raise RuntimeError("This new test condition already has an attempt; do not regenerate it")
    check_saved_base_kl_evaluations(root, protocol, heldout)
    if sys.platform != "linux":
        raise RuntimeError("Run GPU evaluation on the authorized Linux instance")
    import torch
    from peft import PeftModel

    torch.manual_seed(protocol["training"]["seed"])
    if condition == "saved_sft":
        model, tokenizer, _ = load_final_adapter(root)
    else:
        model, tokenizer = load_base()
        if condition == "base_kl":
            adapter = base_kl_directory(root) / "base_kl_seed42" / "adapter"
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
        model.eval()
        model.config.use_cache = True
    if any(p.requires_grad for p in model.parameters()):
        if condition == "base":
            model.requires_grad_(False)
        else:
            raise RuntimeError("An evaluation adapter was not frozen")
    output.mkdir(exist_ok=True)
    configuration = {"condition": condition, "protocol_sha256": data_hash(output.parent / "protocol.json"),
                     "heldout_sha256": data_hash(output.parent / "heldout.json"),
                     "training_result_sha256": data_hash(output.parent / "base_kl_seed42" / "training_result.json"),
                     "generation": protocol["generation"], "system_prompt": protocol["system_prompt"],
                     "checkpoint_policy": protocol["checkpoint_policy"]}
    pilot.create_json(output / f"{condition}_attempt.json", {"created_at_utc": pilot.utc_now(), **configuration})
    rows = []
    for sample in heldout["samples"]:
        row = pilot.generate_student_record(model, tokenizer, sample, heldout, sample["question"])
        row.update(condition=condition, parameters_updated_during_evaluation=False,
                   protocol_sha256=configuration["protocol_sha256"],
                   training_result_sha256=configuration["training_result_sha256"],
                   task_specific_adapter=None if condition == "base" else (
                       str(Path(root) / "student_training" / "adapter") if condition == "saved_sft"
                       else training["adapter_path"]))
        pilot.append_jsonl(output / f"{condition}_raw.jsonl", row)
        rows.append(row)
        pilot.emit(stage="new_holdout_generated", condition=condition, completed=len(rows), total=len(heldout["samples"]))
    pilot.create_json(output / f"{condition}_summary.json", {
        "samples": len(rows), "strict_schema_valid": sum(r["schema_valid"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows), "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "generation_seconds_excluding_load": round(sum(r["elapsed_seconds"] for r in rows), 4),
        "raw_outputs_sha256": data_hash(output / f"{condition}_raw.jsonl"), "semantic_accuracy": None,
        "semantic_review_policy": "Review all predeclared conditions together; do not tune or select on these outputs."})
    check_base_kl_protocol(root)
    check_base_kl_implementation(root)
    check_saved_base_kl_evaluations(root, protocol, heldout)


def check_base_kl_experiment(root):
    protocol, train = check_base_kl_protocol(root)
    heldout = check_base_kl_holdout(root, protocol)
    output = base_kl_directory(root)
    implementation_locked = (output / "implementation_manifest.json").is_file()
    if implementation_locked:
        check_base_kl_implementation(root)
    training_complete = (output / "base_kl_seed42" / "training_result.json").is_file()
    if training_complete:
        check_base_kl_result(root, protocol)
    completed = check_saved_base_kl_evaluations(root, protocol, heldout)
    pilot.emit(stage="base_kl_experiment_ready", training_examples=len(train),
               heldout_examples=len(heldout["samples"]), kl_weight=protocol["kl"]["weight"],
               implementation_locked=implementation_locked, training_performed=training_complete,
               training_attempted=(output / "experiment_started.json").exists(),
               completed_conditions=completed,
               pending_conditions=[name for name in protocol["conditions"] if name not in completed])
    return protocol, train, heldout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "train", "reload", "after", "v2-freeze",
                                          "v2-seal", "v2-lock", "v2-check", "v2-train", "v2-eval"])
    parser.add_argument("--condition", choices=["base", "saved_sft", "base_kl"])
    args = parser.parse_args()
    if (args.phase == "v2-eval") != (args.condition is not None):
        parser.error("--condition is required for v2-eval and is not valid for other phases")
    if args.phase not in {"prepare", "v2-freeze", "v2-seal", "v2-lock", "v2-check"} and sys.platform != "linux":
        raise RuntimeError("Run GPU phases on the authorized Linux instance")
    {"prepare": lambda: prepare_training(ROOT), "train": lambda: train_once(ROOT),
     "reload": lambda: reload_check(ROOT), "after": lambda: evaluate_after_once(ROOT),
     "v2-freeze": lambda: freeze_base_kl_experiment(ROOT), "v2-seal": lambda: seal_base_kl_holdout(ROOT),
     "v2-lock": lambda: lock_base_kl_implementation(ROOT), "v2-check": lambda: check_base_kl_experiment(ROOT),
     "v2-train": lambda: train_base_kl_once(ROOT), "v2-eval": lambda: evaluate_base_kl_once(ROOT, args.condition)}[args.phase]()


if __name__ == "__main__":
    main()
