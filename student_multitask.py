import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import urllib.parse
import urllib.request

import modeling_pilot as pilot
import student_train as training

ROOT = Path(__file__).resolve().parent
DIRECTORY = "student_training_v6"
SOLVE_SYSTEM = (
    "Solve the supplied mathematical scenario. Define the symbols you use, translate the scenario's "
    "conditions faithfully, and give a concise mathematical derivation followed by the final answer. "
    "Use only conditions stated or logically implied by this scenario; do not import missing information "
    "from another problem. This is the solving task, not the four-part modeling task."
)
DECISIONS = {"direct_reuse", "needs_adaptation", "uncertain", "mismatch", "invalid_solution"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def folder(root):
    root = Path(root).resolve()
    out = root / DIRECTORY
    if not root.is_dir() or out.is_symlink() or (out.exists() and not out.is_dir()):
        raise RuntimeError("Unexpected multitask artifact directory")
    return out


def create(path, value):
    if path.exists():
        if load(path) != value:
            raise RuntimeError("Existing multitask artifact differs: " + path.name)
    else:
        pilot.create_json(path, value)


def original_training(root):
    root = Path(root)
    manifest = load(root / "student_training_v3/training_manifest.json")
    path = root / "student_training_v3/critique_train.jsonl"
    if manifest["examples"] != 37 or digest(path) != manifest["critique_train_sha256"]:
        raise RuntimeError("The original37 modeling supervision changed")
    rows = pilot.load_jsonl(path)
    if len(rows) != 37 or [r["source_id"] for r in rows] != manifest["source_ids"]:
        raise RuntimeError("Frozen training originals changed")
    source = {r["id"]: {"question": r["question"], "ori_question": r["ori_question"]}
              for r in pilot.load_jsonl(root / "ContextMATH/data/MATH-500/SG.jsonl") if r["id"] in manifest["source_ids"]}
    for row in rows:
        if (len(row["prompt"]) != 2 or row["prompt"][0] != {"role": "system", "content": pilot.SYSTEM_PROMPT}
                or row["prompt"][1] != {"role": "user", "content": source[row["source_id"]]["question"]}
                or len(row["completion"]) != 1 or row["completion"][0]["role"] != "assistant"):
            raise RuntimeError("Modeling prompt or original scenario changed")
    return manifest, rows, source


def source_lookup(root, source):
    import pyarrow.parquet as pq

    manifest = load(Path(root) / "modeling_primary/source_manifest.json")
    lookup = {}
    wanted = {"".join(row["ori_question"].split()) for row in source.values()}
    for item in manifest["files"]:
        path = Path(root) / item["local_file"]
        if digest(path) != item["sha256"]:
            raise RuntimeError("Native source bytes changed")
        for index, row in enumerate(pq.read_table(path, columns=["problem"]).to_pylist()):
            key = "".join(row["problem"].split())
            if key in wanted:
                if key in lookup:
                    raise RuntimeError("A training original has multiple native source rows")
                lookup[key] = {"config": item["dataset_file"].split("/")[0], "row_index": index,
                               "problem": row["problem"]}
    if set(lookup) != wanted:
        raise RuntimeError("Training-only source mapping is incomplete")
    return manifest, lookup


def json_url(url):
    with urllib.request.urlopen(url, timeout=45) as response:
        return json.loads(response.read().decode("utf-8"))


def collect(root):
    manifest, labels, source = original_training(root)
    out = folder(root)
    out.mkdir(exist_ok=True)
    if (out / "source_solutions.json").exists():
        raise RuntimeError("Training-only solution bank already collected; do not refetch")
    native, lookup = source_lookup(root, source)
    metadata_url = "https://huggingface.co/api/datasets/" + native["dataset"]
    metadata = json_url(metadata_url)
    if metadata["sha"] != native["revision"]:
        raise RuntimeError("The question-only viewer no longer matches the pinned source revision")
    existing_path = out / "source_units.jsonl"
    existing = pilot.load_jsonl(existing_path) if existing_path.exists() else []
    if [r["source_id"] for r in existing] != manifest["source_ids"][:len(existing)]:
        raise RuntimeError("Collected training solutions are not an intact frozen prefix")
    samples = list(existing)
    for source_id in manifest["source_ids"][len(samples):]:
        scenario = source[source_id]
        original = lookup["".join(scenario["ori_question"].split())]
        params = {"dataset": native["dataset"], "config": original["config"], "split": "test",
                  "offset": original["row_index"], "length": 1}
        url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(params)
        pilot.append_jsonl(out / "source_fetch_attempts.jsonl", {"source_id": source_id, "url": url,
                           "source_revision": native["revision"], "question_sha256": text_hash(original["problem"])})
        packet = json_url(url)
        if len(packet["rows"]) != 1 or packet["rows"][0]["row_idx"] != original["row_index"]:
            raise RuntimeError("The training-only request returned the wrong number of originals")
        value = packet["rows"][0]["row"]
        if value["problem"] != original["problem"] or not isinstance(value.get("solution"), str) or not value["solution"].strip():
            raise RuntimeError("The source question/solution does not match the frozen training original")
        row = {"source_id": source_id, "scenario": scenario["question"], "reference_problem": value["problem"],
               "native_solution": value["solution"], "subject": value["type"], "level": value["level"],
               "native_config": original["config"], "native_row_index": original["row_index"],
               "native_dataset": native["dataset"], "native_revision": native["revision"],
               "scenario_sha256": text_hash(scenario["question"]), "solution_sha256": text_hash(value["solution"])}
        pilot.append_jsonl(existing_path, row)
        samples.append(row)
        pilot.emit(stage="training_solution_collected", completed=len(samples), total=37)
    if json_url(metadata_url)["sha"] != native["revision"]:
        raise RuntimeError("Source revision changed during collection")
    protected = {"student_training_v3/training_manifest.json": digest(Path(root) / "student_training_v3/training_manifest.json"),
                 "student_training_v3/critique_train.jsonl": digest(Path(root) / "student_training_v3/critique_train.jsonl"),
                 "student_training_v3/matched_teacher_train.jsonl": digest(Path(root) / "student_training_v3/matched_teacher_train.jsonl"),
                 "modeling_primary/evaluation/final_summary.json": digest(Path(root) / "modeling_primary/evaluation/final_summary.json")}
    bank = {"schema_version": 1, "samples": samples, "training_source_ids": manifest["source_ids"],
            "source_revision": native["revision"], "source_columns_read_from_local_parquet": ["problem"],
            "remote_solution_rows_requested": 37, "heldout_solution_rows_requested": 0,
            "model_training_or_generation_performed": False, "protected_artifact_sha256": protected}
    create(out / "source_solutions.json", bank)
    design = {"schema_version": 1, "source_solutions_sha256": digest(out / "source_solutions.json"),
              "source_ids": manifest["source_ids"], "modeling_label_file": "student_training_v3/critique_train.jsonl",
              "modeling_label_sha256": digest(Path(root) / "student_training_v3/critique_train.jsonl"),
              "solve_system_prompt": SOLVE_SYSTEM, "solve_user_prompt": "The exact same original SG scenario, no reference problem/answer in prompt",
              "conditions": {"modeling_repeated": "Two unchanged modeling examples per original",
                             "modeling_plus_solving": "One unchanged modeling example and one audited solving example per same original"},
              "planned_training_units_per_arm_if_all37_labels_ready": 74,
              "planned_epochs": 3, "seed": 42, "per_device_batch_size": 1, "gradient_accumulation_steps": 4,
              "planned_optimizer_steps_per_arm": 57, "max_length": 4096,
              "loss_policy": "Each completion has its own token-mean cross entropy; the two task slots receive equal weight. Do not normalize across all variable-length task tokens together.",
              "loss_meaning": "This replaces one modeling repetition by an auxiliary solving example, not identical modeling exposure or identical token budget. Compare to a new matched57-step control, never call the old30-step model the matched control.",
              "sampler_policy": "Shuffle original-question pairs, not individual task rows. Each optimizer group contains both task slots for one or two originals; the last group also keeps both slots. This preserves equal task weight per update under gradient accumulation.",
              "data_gate": "Only unchanged native solutions independently confirmed correct, scenario-equivalent and self-contained may be directly reused. Adaptations need a separately reviewed version; unknown/mismatch/invalid cannot silently be trained.",
              "experiment_gate": "Prototype/tokenization only. No actual training before auxiliary data, a fresh independent evaluation protocol and final implementation are sealed.",
              "deployment": "Only the original four-array modeling prompt is used at inference; solving is a training-only auxiliary task.",
              "contamination": "Old50/80/100 predictions and errors must not become labels, preference pairs, prompt tuning or new unseen evaluation.",
              "training_authorized_by_this_artifact": False}
    create(out / "design.json", design)
    return bank, design


def check_bank(root):
    out = folder(root)
    bank = load(out / "source_solutions.json")
    design = load(out / "design.json")
    manifest, labels, source = original_training(root)
    if (design["source_solutions_sha256"] != digest(out / "source_solutions.json")
            or design["source_ids"] != manifest["source_ids"] or design["solve_system_prompt"] != SOLVE_SYSTEM
            or design["modeling_label_sha256"] != digest(Path(root) / design["modeling_label_file"])
            or bank["training_source_ids"] != manifest["source_ids"] or len(bank["samples"]) != 37
            or [r["source_id"] for r in bank["samples"]] != manifest["source_ids"]
            or design["planned_training_units_per_arm_if_all37_labels_ready"] != 74
            or design["planned_epochs"] != 3 or design["seed"] != 42 or design["per_device_batch_size"] != 1
            or design["gradient_accumulation_steps"] != 4 or design["max_length"] != 4096
            or design["planned_optimizer_steps_per_arm"] != 57 or design["training_authorized_by_this_artifact"] is not False):
        raise RuntimeError("Multitask prototype sources or configuration changed")
    for name, expected in bank["protected_artifact_sha256"].items():
        if digest(Path(root) / name) != expected:
            raise RuntimeError("Protected old artifact changed: " + name)
    for row in bank["samples"]:
        if (row["scenario"] != source[row["source_id"]]["question"] or row["scenario_sha256"] != text_hash(row["scenario"])
                or row["solution_sha256"] != text_hash(row["native_solution"])):
            raise RuntimeError("A candidate solution or original scenario changed")
    return bank, design, labels


def build_preflight_units(labels, samples):
    by_id = {row["source_id"]: row for row in samples}
    if len(by_id) != len(samples) or set(by_id) != {r["source_id"] for r in labels}:
        raise RuntimeError("Auxiliary task originals do not exactly match the modeling originals")
    output = {"modeling_repeated": [], "modeling_plus_solving": []}
    for label in labels:
        i = label["source_id"]
        for slot in [0, 1]:
            modeling = {**label, "unit_id": f"{i}:slot{slot}", "task": "modeling"}
            output["modeling_repeated"].append(modeling)
            if slot == 0:
                output["modeling_plus_solving"].append(modeling)
            else:
                output["modeling_plus_solving"].append({"source_id": i, "source_dataset": label["source_dataset"],
                    "unit_id": f"{i}:slot1", "task": "solving_candidate_not_training_ready",
                    "prompt": [{"role": "system", "content": SOLVE_SYSTEM}, label["prompt"][1]],
                    "completion": [{"role": "assistant", "content": by_id[i]["native_solution"]}]})
    return output


def paired_update_groups(rows, seed=42, epoch=0):
    by_original = {}
    for index, row in enumerate(rows):
        by_original.setdefault(row["source_id"], []).append(index)
    if any(len(indices) != 2 for indices in by_original.values()):
        raise ValueError("Each original must have exactly two task slots")
    originals = list(by_original)
    random.Random(seed + epoch).shuffle(originals)
    return [[index for source_id in originals[start:start + 2] for index in by_original[source_id]]
            for start in range(0, len(originals), 2)]


def completion_labels(prefix, full):
    if not prefix or full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError("Task prompt and completion boundary is not causally aligned")
    return [-100] * len(prefix) + full[len(prefix):]


def sequence_mean_loss(logits, labels):
    import torch
    import torch.nn.functional as F

    token_labels = labels[:, 1:]
    mask = token_labels.ne(-100)
    counts = mask.sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError("Every task requires nonempty completion labels")
    per_token = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), token_labels, reduction="none", ignore_index=-100)
    return ((per_token * mask).sum(dim=1) / counts).mean()


def prepare(root):
    bank, design, labels = check_bank(root)
    out = folder(root)
    decisions = []
    for path in sorted(out.glob("solution_review_batch*.json")):
        packet = load(path)
        if (packet["source_solutions_sha256"] != design["source_solutions_sha256"]
                or packet["heldout_solutions_used"] is not False):
            raise RuntimeError("Auxiliary source review does not match the training-only bank")
        decisions.extend(packet["samples"])
    by_id = {row["source_id"]: row for row in decisions}
    if len(decisions) != 37 or len(by_id) != 37 or set(by_id) != set(design["source_ids"]):
        raise RuntimeError("All37 training solution candidates need exactly one saved quality review")
    for row in decisions:
        if row["decision"] not in DECISIONS or not row.get("note"):
            raise RuntimeError("Invalid auxiliary review")
        if row["decision"] == "direct_reuse" and not all(row.get(k) is True for k in ["solution_correct", "scenario_equivalent", "standalone_variable_binding"]):
            raise RuntimeError("Direct-reuse solution lacks explicit correctness and scenario-grounding review")
    units = build_preflight_units(labels, bank["samples"])
    create(out / "preflight_units.json", {"conditions": units, "tokenization_only": True, "training_allowed": False,
                                         "source_solutions_sha256": design["source_solutions_sha256"]})
    ready = {"schema_version": 1, "reviewed_training_originals": 37,
             "decision_counts": dict(Counter(row["decision"] for row in decisions)),
             "direct_reuse_ids": [i for i in design["source_ids"] if by_id[i]["decision"] == "direct_reuse"],
             "not_ready_ids": [i for i in design["source_ids"] if by_id[i]["decision"] != "direct_reuse"],
             "all37_auxiliary_labels_ready": all(by_id[i]["decision"] == "direct_reuse" for i in design["source_ids"]),
             "preflight_units_sha256": digest(out / "preflight_units.json"), "design_sha256": digest(out / "design.json"),
             "review_file_sha256": {p.name: digest(p) for p in sorted(out.glob("solution_review_batch*.json"))},
             "training_started": False, "fresh_evaluation_protocol_ready": False, "training_allowed": False}
    create(out / "data_readiness.json", ready)
    return ready


def tokenize_check(root, model_path):
    from transformers import AutoTokenizer

    bank, design, labels = check_bank(root)
    out = folder(root)
    readiness = load(out / "data_readiness.json")
    if digest(out / "preflight_units.json") != readiness["preflight_units_sha256"]:
        raise RuntimeError("Preflight-only candidate texts changed")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    conditions = load(out / "preflight_units.json")["conditions"]
    checks = {}
    for condition, rows in conditions.items():
        processed, lengths = training.tokenized_training_rows(tokenizer, rows, design["max_length"])
        completion_lengths = []
        for row in processed:
            prefix = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
            full = tokenizer(row["prompt"] + row["completion"], add_special_tokens=False)["input_ids"]
            mask = completion_labels(prefix, full)
            if mask[:len(prefix)] != [-100] * len(prefix) or mask[len(prefix):] != full[len(prefix):]:
                raise RuntimeError("Constructed completion mask differs from the exact task boundary")
            completion_lengths.append(sum(value != -100 for value in mask))
        groups = paired_update_groups(rows)
        if len(groups) != 19 or sorted(i for group in groups for i in group) != list(range(74)):
            raise RuntimeError("The paired sampler does not cover exactly74 task units")
        if condition == "modeling_plus_solving" and any(
                sum(rows[i]["task"] == "modeling" for i in group) * 2 != len(group) for group in groups):
            raise RuntimeError("A gradient accumulation group has unequal task weights")
        checks[condition] = {"examples": len(rows), "task_counts": dict(Counter(r["task"] for r in rows)),
                             "maximum_total_tokens": max(lengths), "completion_tokens": sum(completion_lengths),
                             "optimizer_steps_if_later_authorized": len(groups) * 3,
                             "paired_original_groups_per_epoch": len(groups), "equal_task_slots_in_each_update": True,
                             "all_prompt_tokens_excluded_from_labels": True}
    record = {"schema_version": 1, "conditions": checks, "source_solutions_sha256": design["source_solutions_sha256"],
              "preflight_units_sha256": digest(out / "preflight_units.json"),
              "actual_model_generation_or_training": False, "optimizer_steps_executed": 0,
              "training_allowed": False, "all37_auxiliary_labels_ready": readiness["all37_auxiliary_labels_ready"]}
    create(out / "tokenization_check.json", record)
    return record


def tensor_fingerprint(parameters):
    import torch

    result = hashlib.sha256()
    for name, parameter in parameters:
        result.update(name.encode("utf-8"))
        result.update(str((tuple(parameter.shape), parameter.dtype)).encode("utf-8"))
        data = parameter.detach().contiguous().view(dtype=torch.uint8).cpu().numpy()
        result.update(memoryview(data).cast("B"))
    return result.hexdigest()


def gradient_check(root, model_path):
    import time
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed

    bank, design, labels = check_bank(root)
    out = folder(root)
    ready = load(out / "data_readiness.json")
    if ready["design_sha256"] != digest(out / "design.json") or ready["training_allowed"] is not False:
        raise RuntimeError("Prototype readiness does not match the fixed design")
    for name, expected in ready["review_file_sha256"].items():
        if digest(out / name) != expected:
            raise RuntimeError("Saved auxiliary quality decisions changed")
    if not (out / "tokenization_check.json").exists():
        raise RuntimeError("Complete tokenizer preflight before inspecting gradients")
    if any((out / name).exists() for name in ["gradient_attempt.json", "gradient_check.json"]):
        raise RuntimeError("This fixed zero-step diagnostic was already attempted")
    if Path(model_path).resolve() != pilot.MODEL_PATH.resolve() or not torch.cuda.is_available():
        raise RuntimeError("Use the already verified original model and GPU environment")
    eligible = ready["direct_reuse_ids"]
    selected = sorted(eligible, key=lambda i: text_hash("multitask-gradient-v6:" + str(i)))[:8]
    if len(selected) != 8:
        raise RuntimeError("Need at least8 directly reusable training pairs for this fixed diagnostic")
    create(out / "gradient_attempt.json", {"selected_training_ids": selected, "seed": 42,
           "source_solutions_sha256": design["source_solutions_sha256"], "optimizer_steps_planned": 0})
    set_seed(42)
    base, tokenizer = training.load_base()
    original_parameters = list(base.named_parameters())
    before = tensor_fingerprint(original_parameters)
    config = load(Path(root) / "student_training_v3/protocol.json")["training"]
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **config["lora"]))
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    trainable = [parameter for name, parameter in model.named_parameters() if parameter.requires_grad and "lora_" in name]
    if not trainable or any(parameter.requires_grad for name, parameter in original_parameters):
        raise RuntimeError("The diagnostic must keep all original base parameters frozen")
    adapter_before = training.adapter_fingerprint(model)
    units = build_preflight_units(labels, bank["samples"])["modeling_plus_solving"]
    by_id = {source_id: [row for row in units if row["source_id"] == source_id] for source_id in selected}
    cases = []
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    for source_id in selected:
        values = []
        gradients = []
        for row in by_id[source_id]:
            processed, _ = training.tokenized_training_rows(tokenizer, [row], design["max_length"])
            example = processed[0]
            prefix = tokenizer(example["prompt"], add_special_tokens=False)["input_ids"]
            full = tokenizer(example["prompt"] + example["completion"], add_special_tokens=False)["input_ids"]
            labels_tensor = torch.tensor([completion_labels(prefix, full)], device="cuda")
            input_ids = torch.tensor([full], device="cuda")
            model.zero_grad(set_to_none=True)
            result = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
            loss = sequence_mean_loss(result.logits, labels_tensor)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite diagnostic loss")
            loss.backward()
            gradient = torch.cat([(parameter.grad.detach().float().flatten().cpu() if parameter.grad is not None
                                   else torch.zeros(parameter.numel())) for parameter in trainable])
            if not torch.isfinite(gradient).all():
                raise RuntimeError("Nonfinite diagnostic gradient")
            values.append(float(loss.detach()))
            gradients.append(gradient)
            del result, loss, input_ids, labels_tensor
        denominator = torch.linalg.vector_norm(gradients[0]) * torch.linalg.vector_norm(gradients[1])
        cosine = float(torch.dot(gradients[0], gradients[1]) / denominator) if denominator > 0 else None
        cases.append({"source_id": source_id, "modeling_loss": values[0], "solving_loss": values[1],
                      "lora_gradient_cosine": cosine})
        del gradients
        pilot.emit(stage="zero_step_gradient_pair_checked", completed=len(cases), total=8)
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    after = tensor_fingerprint(original_parameters)
    adapter_after = training.adapter_fingerprint(model)
    if before != after or adapter_before != adapter_after:
        raise RuntimeError("A parameter changed during the zero-step diagnostic")
    measured = [case["lora_gradient_cosine"] for case in cases if case["lora_gradient_cosine"] is not None]
    record = {"schema_version": 1, "samples": cases, "selected_training_ids": selected, "seed": 42,
              "sampling": "First8 directly reusable training pairs in fixed hash order, no model-outcome selection",
              "source_solutions_sha256": design["source_solutions_sha256"],
              "gradient_cosine_mean": sum(measured) / len(measured) if measured else None,
              "positive_gradient_cosines": sum(value > 0 for value in measured),
              "negative_gradient_cosines": sum(value < 0 for value in measured),
              "base_parameter_tensors_verified": len(original_parameters), "base_tensor_values_unchanged": True,
              "adapter_weights_unchanged": True, "optimizer_steps_executed": 0,
              "model_completions_generated": 0, "forward_backward_evaluations": 16,
              "dropout_disabled_for_comparable_gradient_measurement": True,
              "elapsed_seconds": round(time.monotonic() - started, 3),
              "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 4),
              "training_allowed": False,
              "interpretation": "Only local first-order compatibility at one fresh LoRA initialization. Positive cosine does not establish later training benefit or unseen-question generalization; unknown or flawed solution candidates are excluded."}
    create(out / "gradient_check.json", record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["collect", "check", "prepare", "tokenize-check", "gradient-check"])
    parser.add_argument("--model-path")
    args = parser.parse_args()
    if (args.phase in {"tokenize-check", "gradient-check"}) != (args.model_path is not None):
        parser.error("--model-path is required only for tokenizer or zero-step gradient checks")
    if args.phase == "collect":
        bank, design = collect(ROOT)
        print(json.dumps({"training_solution_candidates": len(bank["samples"]), "heldout_solution_requests": 0,
                          "source_solutions_sha256": digest(folder(ROOT) / "source_solutions.json")}))
    elif args.phase == "check":
        check_bank(ROOT)
        print(json.dumps({"candidate_bank_intact": True, "training_started": False}))
    elif args.phase == "prepare":
        print(json.dumps(prepare(ROOT)))
    elif args.phase == "tokenize-check":
        print(json.dumps(tokenize_check(ROOT, Path(args.model_path))))
    else:
        print(json.dumps(gradient_check(ROOT, Path(args.model_path))))


if __name__ == "__main__":
    main()
