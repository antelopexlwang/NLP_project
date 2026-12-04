import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import modeling_pilot as pilot
import student_train as training
import student_critique as critique
import student_light_audit as history

ROOT = Path(__file__).resolve().parent
DIRECTORY = "modeling_primary"
TARGET_SIZE = 100
SALT = "matched37-native-primary-20261130"
COLUMNS = ("problem", "level", "type")
CONDITIONS = ("base", "matched_teacher", "critique_sft")
FILES = ("matched_primary.py", "test_matched_primary.py", *history.FILES)
IMAGE_PATTERN = re.compile(r"<img|\[asy\]|in the diagram|as shown|shown below|figure below|pictured", re.I)
OUT_OF_SCOPE_PATTERN = re.compile(r"\b(?:election|president|government|minister|military|missile|explosive|weapon|bomb|gun|soldier|politician|senate)\b", re.I)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def output(root):
    root = Path(root).resolve()
    out = root / DIRECTORY
    if not root.is_dir() or out.is_symlink() or (out.exists() and not out.is_dir()):
        raise RuntimeError("Unexpected primary experiment location")
    return out


def original_key(text):
    return "".join(text.split())


def template_key(text):
    return re.sub(r"\d+(?:\.\d+)?", "<number>", " ".join(text.split()))


def stratum(subject, level):
    return subject + " | " + level


def read_sources(root):
    import pyarrow.parquet as parquet

    manifest = load_json(output(root) / "source_manifest.json")
    if (manifest["dataset"] != "EleutherAI/hendrycks_math" or manifest["publisher_license_metadata"] != "mit"
            or manifest["permitted_read_columns"] != list(COLUMNS)
            or manifest["solution_column_read_for_selection_or_modeling"] is not False):
        raise RuntimeError("Unverified primary source metadata")
    rows = []
    for item in manifest["files"]:
        path = Path(root) / item["local_file"]
        if path.is_symlink() or digest(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise RuntimeError("Frozen source shard changed")
        config = item["dataset_file"].split("/")[0]
        table = parquet.read_table(path, columns=list(COLUMNS))
        if set(table.column_names) != set(COLUMNS):
            raise RuntimeError("Only question and metadata columns may be read")
        for index, value in enumerate(table.to_pylist()):
            source_id = f"{config}/test/{index}"
            rows.append({"sample_key": f"{manifest['dataset']}@{manifest['revision']}:{source_id}",
                         "source_dataset": manifest["dataset"] + "/test/native-text", "source_id": source_id,
                         "source_file": item["local_file"], "source_row_index": index, "subject": value["type"],
                         "level": value["level"], "question": value["problem"],
                         "question_sha256": hashlib.sha256(value["problem"].encode("utf-8")).hexdigest()})
    if len(rows) != 5000 or len({r["sample_key"] for r in rows}) != 5000:
        raise RuntimeError("Expected all 5000 source-qualified test originals")
    return manifest, rows


def historical_originals(root):
    names = ["ContextMATH/data/MATH-500/SG.jsonl", "ContextMATH/data/AIME 2024/SG.jsonl",
             "ContextMATH/data/AIME 2025/SG.jsonl"]
    original = []
    for name in names:
        original.extend(row["ori_question"] for row in pilot.load_jsonl(Path(root) / name))
    return names, original


def allocate(counts, size=TARGET_SIZE):
    total = sum(counts.values())
    if total != 37:
        raise RuntimeError("Quota basis must be the frozen 37 training originals")
    base = {key: size * count // total for key, count in counts.items()}
    remainder_order = sorted(counts, key=lambda key: (-(size * counts[key] % total), key))
    for key in remainder_order[:size - sum(base.values())]:
        base[key] += 1
    return dict(sorted(base.items()))


def candidates(root):
    manifest, rows = read_sources(root)
    old_names, old_texts = historical_originals(root)
    old_keys = {original_key(text) for text in old_texts}
    old_templates = {template_key(text) for text in old_texts}
    by_original = {original_key(row["question"]): row for row in rows}
    train = critique.check_training(root)[1]["source_ids"]
    math_rows = pilot.load_jsonl(Path(root) / "ContextMATH/data/MATH-500/SG.jsonl")
    basis = []
    for row in math_rows:
        if row["id"] in train:
            if original_key(row["ori_question"]) not in by_original:
                raise RuntimeError("A training original cannot be assigned verified native metadata")
            basis.append(by_original[original_key(row["ori_question"])])
    if len(basis) != 37:
        raise RuntimeError("Training metadata mapping is incomplete")
    basis_counts = Counter(stratum(row["subject"], row["level"]) for row in basis)
    quotas = allocate(basis_counts)
    excluded = Counter()
    eligible = []
    for row in rows:
        text = row["question"]
        group = stratum(row["subject"], row["level"])
        if row["level"] not in {"Level 4", "Level 5"} or group not in quotas:
            excluded["outside_predeclared_training_metadata_strata"] += 1
        elif original_key(text) in old_keys:
            excluded["historical_original"] += 1
        elif template_key(text) in old_templates:
            excluded["numbers_only_variant_of_historical_original"] += 1
        elif IMAGE_PATTERN.search(text):
            excluded["image_dependency"] += 1
        elif OUT_OF_SCOPE_PATTERN.search(text):
            excluded["out_of_scope_content"] += 1
        else:
            prose = re.sub(r"\$.*?\$", " ", text, flags=re.S)
            prose = re.sub(r"\\[A-Za-z]+", " ", prose)
            if len(re.findall(r"[A-Za-z]{2,}", prose)) < 20:
                excluded["formula_dominant_short_statement"] += 1
            else:
                eligible.append(row)
    groups = defaultdict(list)
    for row in eligible:
        groups[template_key(row["question"])].append(row)
    representatives = []
    alias_groups = []
    order_key = lambda row: (hashlib.sha256((SALT + ":" + row["sample_key"]).encode()).hexdigest(), row["sample_key"])
    for members in groups.values():
        members.sort(key=order_key)
        representatives.append(members[0])
        if len(members) > 1:
            alias_groups.append({"representative_key": members[0]["sample_key"],
                                 "excluded_variant_keys": [row["sample_key"] for row in members[1:]]})
    pool = defaultdict(list)
    for row in representatives:
        pool[stratum(row["subject"], row["level"])].append(row)
    for group, quota in quotas.items():
        pool[group].sort(key=order_key)
        if len(pool[group]) < quota:
            raise RuntimeError("Insufficient independent native candidates for stratum " + group)
    return manifest, dict(pool), quotas, dict(basis_counts), dict(excluded), alias_groups, old_names


def historical_hashes(root):
    old, _, _ = history.check_locked(root)
    names = set(old["protected_artifact_sha256"])
    names.update(p.relative_to(Path(root)).as_posix() for p in (Path(root) / history.DIRECTORY).rglob("*")
                 if p.is_file() and p.suffix in {".json", ".jsonl", ".safetensors"})
    return {name: digest(Path(root) / name) for name in sorted(names)}


def freeze(root):
    out = output(root)
    if (out / "protocol.json").exists():
        raise RuntimeError("The primary protocol is already frozen; do not replace it")
    if any((Path(root) / "student_training_v3" / c / name).exists()
           for c in ["matched_teacher", "critique_sft"]
           for name in ["attempt.json", "training_result.json", "events.jsonl", "adapter", "trainer"]):
        raise RuntimeError("Freeze the primary test before starting matched training")
    manifest, pool, quotas, basis, excluded, aliases, old_names = candidates(root)
    initial = []
    for group, quota in quotas.items():
        initial.extend(pool[group][:min(len(pool[group]), 2 * quota + 4)])
    initial.sort(key=lambda row: row["sample_key"])
    protocol = {"schema_version": 1, "run_name": "matched37_native_text_primary100", "created_at_utc": pilot.utc_now(),
                "source_manifest_sha256": digest(out / "source_manifest.json"), "dataset": manifest["dataset"],
                "dataset_revision": manifest["revision"], "source_columns_read": list(COLUMNS),
                "solution_column_decoded": False, "source_selection_salt": SALT, "primary_originals_target": 100,
                "training_manifest_sha256": digest(Path(root) / "student_training_v3/training_manifest.json"),
                "training_labels_sha256": {name: digest(Path(root) / "student_training_v3" / name)
                                            for name in ["critique_train.jsonl", "matched_teacher_train.jsonl"]},
                "training_stratum_counts": basis, "primary_stratum_quotas": quotas,
                "candidate_order": {group: [row["sample_key"] for row in items] for group, items in sorted(pool.items())},
                "initial_quality_review_keys": [row["sample_key"] for row in initial],
                "mechanical_exclusions": excluded, "numbers_only_alias_groups": aliases,
                "historical_source_sha256": {name: digest(Path(root) / name) for name in old_names},
                "protected_artifact_sha256": historical_hashes(root),
                "quality_policy": "Only original question self-containment, unambiguous mathematical relations and verbal/modeling content. No solution field or model outputs. Reject pure single-expression restatements and missing visual conditions; do not rewrite or repair questions. First accepted originals in each frozen stratum order, with backfill in that same order.",
                "backfill_policy": "If an initial stratum lacks enough accepted questions, review the next unreviewed originals in its already frozen order; never lower the target or choose on model difficulty/performance.",
                "primary_style": "Native original competition text, not newly generated SG. Same seven math types and Level4/5 metadata weighted by the frozen 37 train originals; native prose is generally shorter/more explicit than SG. Do not claim exact narrative-distribution identity.",
                "pretraining_exposure": "Unknown public-benchmark exposure; independent of this project's used originals is not globally unseen pretraining data.",
                "original_unit_policy": "One source original per unit; exact historical originals and numbers-only template variants excluded. Known aliases kept together, no story rewriting or new numerical perturbations.",
                "conditions": list(CONDITIONS), "primary_comparison": "critique_sft minus matched_teacher",
                "secondary_comparisons": ["critique_sft minus base", "matched_teacher minus base"],
                "training": load_json(Path(root) / "student_training_v3/protocol.json")["training"],
                "matched_examples": 37, "optimizer_steps": 30, "epochs": 3, "seed": 42,
                "checkpoint_policy": "One final adapter per matched arm, no checkpoint/seed selection; old44 SFT adapter is not retrained.",
                "generation": {"system_prompt": pilot.SYSTEM_PROMPT, "max_new_tokens": 1536,
                               "max_total_tokens": 4096, "decoding": "greedy", "seed": 42},
                "evaluation_recovery": "Preserve one saved output per original/condition and all attempt records. Explicit continue-missing reuses saved outputs unchanged; do not automatically regenerate an attempted question without a saved response or select by semantic outcome.",
                "semantic_review": "Anonymized assistant source/output review, no source solution/answer field. Allow true equivalence, report uncertainty separately, format and computation separately, original is the paired inference unit. This is not independent expert gold.",
                "supplementary_aime_policy": "Existing60 AIME with only26 quality-accepted sources is a separate optional stress test, not the primary100 or a directly comparable MATH percentage.",
                "research_boundary": "Old50/80 and all their errors never become new training examples or parameter-selection feedback. Primary100 is closed until both final matched adapters and reload checks exist; after outputs are seen it cannot be reused as unseen tuning feedback."}
    critique.create_json(out / "protocol.json", protocol)
    training.write_once_json(out / "candidate_inputs.json", {"samples": initial, "source_solution_included": False})
    pilot.emit(stage="primary_candidates_frozen", target=100, initial_quality_review=len(initial),
               independent_candidates=sum(len(v) for v in pool.values()), model_training_performed=False)
    return protocol


def check_protocol(root):
    out = output(root)
    p = load_json(out / "protocol.json")
    history.check_locked(root)
    critique.check_training(root)
    if (p["source_selection_salt"] != SALT or p["primary_originals_target"] != 100
            or p["conditions"] != list(CONDITIONS) or p["matched_examples"] != 37
            or p["optimizer_steps"] != 30 or p["epochs"] != 3 or p["seed"] != 42
            or p["source_columns_read"] != list(COLUMNS) or p["solution_column_decoded"] is not False
            or p["training"] != load_json(Path(root) / "student_training_v3/protocol.json")["training"]
            or p["generation"] != {"system_prompt": pilot.SYSTEM_PROMPT, "max_new_tokens": 1536,
                                   "max_total_tokens": 4096, "decoding": "greedy", "seed": 42}):
        raise RuntimeError("Frozen matched experiment design changed")
    if (digest(out / "source_manifest.json") != p["source_manifest_sha256"]
            or digest(Path(root) / "student_training_v3/training_manifest.json") != p["training_manifest_sha256"]):
        raise RuntimeError("Source or matched supervision manifest changed")
    for name, value in p["training_labels_sha256"].items():
        if digest(Path(root) / "student_training_v3" / name) != value:
            raise RuntimeError("The matched37 labels changed")
    for name, value in p["protected_artifact_sha256"].items():
        if digest(Path(root) / name) != value:
            raise RuntimeError("Protected historical artifact changed: " + name)
    manifest, pool, quotas, basis, excluded, aliases, old_names = candidates(root)
    if ({group: [row["sample_key"] for row in items] for group, items in sorted(pool.items())} != p["candidate_order"]
            or quotas != p["primary_stratum_quotas"] or basis != p["training_stratum_counts"]
            or excluded != p["mechanical_exclusions"] or aliases != p["numbers_only_alias_groups"]):
        raise RuntimeError("Candidate eligibility, order or matching strata changed")
    by_key = {row["sample_key"]: row for items in pool.values() for row in items}
    initial = load_json(out / "candidate_inputs.json")
    expected_initial = [by_key[key] for key in p["initial_quality_review_keys"]]
    if initial["samples"] != expected_initial or initial["source_solution_included"] is not False:
        raise RuntimeError("Quality-review candidate text or answer-free boundary changed")
    return p, pool


def requested_catalog(root, p):
    out = output(root)
    initial = load_json(out / "candidate_inputs.json")["samples"]
    if [row["sample_key"] for row in initial] != p["initial_quality_review_keys"]:
        raise RuntimeError("Requested initial review set changed")
    catalog = {row["sample_key"]: {"row": row, "candidate_index": i, "file": "candidate_inputs.json"}
               for i, row in enumerate(initial)}
    source_by_key = None
    allowed_keys = {key for group in p["candidate_order"].values() for key in group}
    for path in sorted(out.glob("backfill_inputs*.json")):
        if source_by_key is None:
            source_by_key = {row["sample_key"]: row for row in read_sources(root)[1]}
        packet = load_json(path)
        if packet["protocol_sha256"] != digest(out / "protocol.json") or packet["selection_used_model_outputs"] is not False:
            raise RuntimeError("Backfill review packet is incompatible with the frozen design")
        for row in packet["samples"]:
            if row["sample_key"] not in allowed_keys or row != source_by_key.get(row["sample_key"]):
                raise RuntimeError("Backfill source text is not an untouched frozen candidate")
            if row["sample_key"] in catalog:
                raise RuntimeError("A primary candidate was requested twice")
            catalog[row["sample_key"]] = {"row": row, "candidate_index": len(catalog), "file": path.name}
    return catalog


def request_backfill(root):
    p, pool = check_protocol(root)
    out = output(root)
    if (out / "heldout.json").exists():
        raise RuntimeError("Primary test is sealed, no more candidate review")
    decisions = quality_decisions(root, p)
    catalog = requested_catalog(root, p)
    if set(catalog) - set(decisions):
        return []
    additional = []
    for group, quota in p["primary_stratum_quotas"].items():
        accepted = sum(decisions.get(row["sample_key"], {}).get("decision") == "accept" for row in pool[group])
        if accepted < quota:
            missing = quota - accepted
            additional.extend([row for row in pool[group] if row["sample_key"] not in catalog][:2 * missing + 2])
    if not additional:
        return []
    existing = sorted(out.glob("backfill_inputs*.json"))
    name = f"backfill_inputs{len(existing) + 1:02d}.json"
    training.write_once_json(out / name, {"samples": sorted(additional, key=lambda row: row["sample_key"]),
                                         "protocol_sha256": digest(out / "protocol.json"), "selection_used_model_outputs": False})
    pilot.emit(stage="primary_backfill_requested", samples=len(additional), file=name)
    return additional


def quality_decisions(root, p):
    out = output(root)
    rows = []
    catalog = requested_catalog(root, p)
    for path in sorted(out.glob("quality_review_batch*.json")):
        batch = load_json(path)
        if (batch["protocol_sha256"] != digest(out / "protocol.json")
                or batch.get("candidate_inputs_sha256") != digest(out / "candidate_inputs.json")
                or batch["model_outputs_used"] is not False or batch["source_solution_used"] is not False):
            raise RuntimeError("Primary source review violated the frozen input-only rule")
        for row in batch["samples"]:
            requested = catalog.get(row["sample_key"])
            if requested is None:
                raise RuntimeError("Duplicate or unknown primary quality decision")
            source = requested["row"]
            if (row.get("source_id") != source["source_id"]
                    or row.get("candidate_index") != requested["candidate_index"]
                    or row.get("task_style") not in {"native_story", "geometric_description", "mathematical_relational", "formula_only", "unresolved"}):
                raise RuntimeError("Quality decision source identity, review index or style is inconsistent")
            if requested["file"] != "candidate_inputs.json" and (
                    batch.get("backfill_input_file") != requested["file"]
                    or batch.get("backfill_inputs_sha256") != digest(out / requested["file"])):
                raise RuntimeError("Backfill review does not match its frozen source packet")
            rows.append(row)
    indexed = {row["sample_key"]: row for row in rows}
    if len(rows) != len(indexed):
        raise RuntimeError("Duplicate or unknown primary quality decision")
    for row in rows:
        if (row["decision"] not in {"accept", "reject", "uncertain"} or not isinstance(row.get("reason"), str) or not row["reason"]
                or not isinstance(row.get("required"), list) or not row["required"]
                or not all(isinstance(value, str) and value.strip() for value in row["required"])
                or not isinstance(row.get("target"), str) or not row["target"]
                or row["decision"] == "accept" and row["task_style"] in {"formula_only", "unresolved"}):
            raise RuntimeError("Incomplete primary source quality reference")
    return indexed


def selected_originals(p, pool, decisions):
    if not set(p["initial_quality_review_keys"]) <= set(decisions):
        raise RuntimeError("Initial quality review must be completed before sealing")
    selected = []
    for group, quota in p["primary_stratum_quotas"].items():
        accepted = [row for row in pool[group] if decisions.get(row["sample_key"], {}).get("decision") == "accept"]
        if len(accepted) < quota:
            raise RuntimeError("Use frozen-order backfill rather than lowering primary size: " + group)
        final = accepted[:quota]
        last = max(p["candidate_order"][group].index(row["sample_key"]) for row in final)
        if not set(p["candidate_order"][group][:last + 1]) <= set(decisions):
            raise RuntimeError("Unreviewed earlier originals were skipped")
        selected.extend(final)
    selected.sort(key=lambda row: hashlib.sha256((SALT + ":evaluation:" + row["sample_key"]).encode()).hexdigest())
    if len(selected) != 100 or len({template_key(row["question"]) for row in selected}) != 100:
        raise RuntimeError("Primary test is not 100 independent original groups")
    return selected


def reference_for(selected, decisions):
    return {"samples": [{"sample_key": row["sample_key"], "source_id": row["source_id"],
                         "required": decisions[row["sample_key"]]["required"], "target": decisions[row["sample_key"]]["target"],
                         "reason": decisions[row["sample_key"]]["reason"], "task_style": decisions[row["sample_key"]]["task_style"]}
                        for row in selected],
            "source_solution_used": False, "training_use_allowed": False, "independent_human_gold": False}


def seal(root):
    p, pool = check_protocol(root)
    out = output(root)
    if (out / "heldout.json").exists():
        raise RuntimeError("Primary test already sealed; never replace")
    decisions = quality_decisions(root, p)
    selected = selected_originals(p, pool, decisions)
    review_hashes = {path.name: digest(path) for path in sorted(out.glob("quality_review_batch*.json"))}
    reference = reference_for(selected, decisions)
    training.write_once_json(out / "review_reference.json", reference)
    heldout = {"schema_version": 1, "protocol_sha256": digest(out / "protocol.json"),
               "reference_sha256": digest(out / "review_reference.json"),
               "source_manifest_sha256": digest(out / "source_manifest.json"), "quality_review_files_sha256": review_hashes,
               "samples": selected, "model_outputs_used_for_selection": False, "source_solution_included": False,
               "independent_human_gold": False}
    critique.create_json(out / "heldout.json", heldout)
    pilot.emit(stage="primary_test_sealed", independent_originals=100, training_performed=False)
    return heldout


def check_holdout(root):
    p, pool = check_protocol(root)
    out = output(root)
    h = load_json(out / "heldout.json")
    if h["protocol_sha256"] != digest(out / "protocol.json") or h["source_manifest_sha256"] != digest(out / "source_manifest.json"):
        raise RuntimeError("Primary holdout dependency changed")
    for name, value in h["quality_review_files_sha256"].items():
        if digest(out / name) != value:
            raise RuntimeError("Frozen primary source review changed")
    if (len(h["samples"]) != 100 or len({r["sample_key"] for r in h["samples"]}) != 100
            or h["model_outputs_used_for_selection"] is not False or h["source_solution_included"] is not False):
        raise RuntimeError("Primary selection or answer-free boundary changed")
    if set(h["quality_review_files_sha256"]) != {path.name for path in out.glob("quality_review_batch*.json")}:
        raise RuntimeError("Frozen primary review file set changed")
    decisions = quality_decisions(root, p)
    expected = selected_originals(p, pool, decisions)
    reference = reference_for(expected, decisions)
    reference_text = json.dumps(reference, ensure_ascii=False, indent=2) + "\n"
    if (h["reference_sha256"] != digest(out / "review_reference.json")
            or (out / "review_reference.json").read_text(encoding="utf-8") != reference_text):
        raise RuntimeError("Primary semantic reference differs from frozen source-only quality decisions")
    if h["samples"] != expected:
        raise RuntimeError("Primary originals or order no longer match frozen quality selection")
    candidates_by_key = {row["sample_key"]: row for items in pool.values() for row in items}
    for row in h["samples"]:
        if row != candidates_by_key.get(row["sample_key"]) or set(row) & {"solution", "answer", "model_output"}:
            raise RuntimeError("Holdout is not untouched question-only source content")
    return p, h


def lock(root):
    p, h = check_holdout(root)
    out = output(root)
    if (out / "implementation_manifest.json").exists() or any((out / "evaluation").glob("*")):
        raise RuntimeError("Primary implementation already locked or evaluation started")
    m = {"protocol_sha256": digest(out / "protocol.json"), "heldout_sha256": digest(out / "heldout.json"),
         "reference_sha256": digest(out / "review_reference.json"),
         "source_quality_protocol_sha256": digest(out / "source_quality_protocol.json"),
         "semantic_review_protocol_sha256": digest(out / "semantic_review_protocol.json"),
         "source_independence_review_sha256": digest(out / "source_independence_review.json"),
         "files_sha256": {name: digest(Path(root) / name) for name in FILES},
         "training_performed": False, "test_outputs_seen": False}
    critique.create_json(out / "implementation_manifest.json", m)
    return m


def check_locked(root):
    p, h = check_holdout(root)
    out = output(root)
    m = load_json(out / "implementation_manifest.json")
    if (m["protocol_sha256"] != digest(out / "protocol.json") or m["heldout_sha256"] != digest(out / "heldout.json")
            or m["reference_sha256"] != digest(out / "review_reference.json")
            or m["source_quality_protocol_sha256"] != digest(out / "source_quality_protocol.json")
            or m["semantic_review_protocol_sha256"] != digest(out / "semantic_review_protocol.json")
            or m["source_independence_review_sha256"] != digest(out / "source_independence_review.json")
            or set(m["files_sha256"]) != set(FILES)):
        raise RuntimeError("Primary implementation lock changed")
    for name, expected in m["files_sha256"].items():
        if digest(Path(root) / name) != expected:
            raise RuntimeError("Locked experiment implementation changed: " + name)
    for name, module in [("matched_primary.py", sys.modules[__name__]), ("student_light_audit.py", history),
                         ("student_critique.py", critique), ("student_train.py", training), ("modeling_pilot.py", pilot)]:
        if digest(module.__file__) != m["files_sha256"][name]:
            raise RuntimeError("Loaded module differs from the primary lock")
    return p, h


def context_check(root):
    p, h = check_locked(root)
    out = output(root)
    if (out / "context_check.json").exists():
        raise RuntimeError("Context preflight already exists")
    if sys.platform != "linux":
        raise RuntimeError("Use the authorized tokenizer/model environment")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(pilot.MODEL_PATH, local_files_only=True, trust_remote_code=False)
    lengths = []
    for row in h["samples"]:
        messages = [{"role": "system", "content": pilot.SYSTEM_PROMPT}, {"role": "user", "content": row["question"]}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        n = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if n + p["generation"]["max_new_tokens"] > p["generation"]["max_total_tokens"]:
            raise RuntimeError("A frozen primary question exceeds unchanged context budget")
        lengths.append(n)
    critique.create_json(out / "context_check.json", {"samples": 100, "minimum_prompt_tokens": min(lengths),
                                                     "maximum_prompt_tokens": max(lengths),
                                                     "heldout_sha256": digest(out / "heldout.json"),
                                                     "training_or_generation_performed": False})


def validate_training_result(result, condition, expected_ids):
    if (result.get("condition") != condition or result.get("examples") != 37
            or result.get("optimizer_steps") != 30 or result.get("seed") != 42
            or result.get("source_ids") != expected_ids
            or not math.isclose(float(result.get("epochs", -1)), 3.0, abs_tol=1e-8)
            or result.get("adapter_weights_changed") is not True or result.get("base_weights_updated") is not False
            or not math.isfinite(float(result.get("training_loss", float("nan"))))):
        raise RuntimeError("Matched training result violates the fixed originals, budget or frozen-base contract")


def parameter_fingerprint(parameters):
    import torch

    h = hashlib.sha256()
    for name, parameter in parameters:
        h.update(name.encode("utf-8"))
        h.update(str((tuple(parameter.shape), parameter.dtype)).encode("utf-8"))
        data = parameter.detach().contiguous().view(dtype=torch.uint8).cpu().numpy()
        h.update(memoryview(data).cast("B"))
    return h.hexdigest()


def train_once(root, condition):
    p, h = check_locked(root)
    if condition not in {"matched_teacher", "critique_sft"}:
        raise ValueError("The base condition is never trained")
    out = output(root)
    preflight = load_json(out / "context_check.json")
    if preflight["heldout_sha256"] != digest(out / "heldout.json"):
        raise RuntimeError("Primary context preflight does not match sealed test")
    if any((out / "evaluation").glob("*")):
        raise RuntimeError("Primary outputs already opened; do not retrain")
    path = out / f"{condition}_training_record.json"
    if path.exists() or (out / f"{condition}_training_witness.json").exists():
        raise RuntimeError("Matched training was already attempted; validate saved result, do not rerun")
    critique.create_json(out / f"{condition}_training_witness.json", {"created_at_utc": pilot.utc_now(),
                         "primary_protocol_sha256": digest(out / "protocol.json"),
                         "primary_heldout_sha256": digest(out / "heldout.json"), "condition": condition,
                         "matched_examples": 37, "optimizer_steps": 30})
    original_loader = training.load_base
    observation = {}

    def observed_loader():
        base, tokenizer = original_loader()
        parameters = list(base.named_parameters())
        if any("lora_" in name for name, _ in parameters):
            raise RuntimeError("The matched training base already contains an adapter")
        observation["parameters"] = parameters
        observation["before"] = parameter_fingerprint(parameters)
        return base, tokenizer

    training.load_base = observed_loader
    try:
        critique.train_once(root, condition)
    finally:
        training.load_base = original_loader
    old_protocol, manifest, _, _ = critique.check_training(root)
    critique.check_adapter(root, condition, old_protocol, manifest)
    result_path = Path(root) / "student_training_v3" / condition / "training_result.json"
    result = load_json(result_path)
    validate_training_result(result, condition, manifest["source_ids"])
    after = parameter_fingerprint(observation["parameters"])
    if after != observation["before"] or any(parameter.requires_grad for _, parameter in observation["parameters"]):
        raise RuntimeError("Original base tensors changed or remained trainable")
    critique.create_json(path, {"condition": condition, "source_training_result_sha256": digest(result_path),
                               "heldout_sha256": digest(out / "heldout.json"), "result": result,
                               "base_parameter_fingerprint_before": observation["before"],
                               "base_parameter_fingerprint_after": after,
                               "all_original_base_parameter_tensors_verified": len(observation["parameters"]),
                               "base_tensor_values_unchanged": True})
    check_locked(root)


def reload_adapter(root, condition):
    p, h = check_locked(root)
    if condition not in {"matched_teacher", "critique_sft"}:
        raise ValueError("Reload only the trained arms")
    out = output(root)
    if (out / f"{condition}_reload.json").exists():
        raise RuntimeError("Independent reload check already saved")
    record = load_json(out / f"{condition}_training_record.json")
    result_path = Path(root) / "student_training_v3" / condition / "training_result.json"
    if record["source_training_result_sha256"] != digest(result_path):
        raise RuntimeError("Fixed final training result changed")
    old_protocol, manifest, _, _ = critique.check_training(root)
    adapter = critique.check_adapter(root, condition, old_protocol, manifest)
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    base, tokenizer = training.load_base()
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False, local_files_only=True)
    model.eval()
    saved = load_file(adapter / "adapter_model.safetensors", device="cpu")
    loaded = get_peft_model_state_dict(model)
    if set(saved) != set(loaded) or not all(torch.equal(saved[k], loaded[k].detach().cpu().to(saved[k].dtype)) for k in saved):
        raise RuntimeError("Reloaded adapter tensors differ from fixed saved weights")
    if any(v.requires_grad for v in model.parameters()):
        raise RuntimeError("Reloaded inference adapter is not frozen")
    critique.create_json(out / f"{condition}_reload.json", {"condition": condition, "passed": True,
                         "adapter_tensors_verified": len(saved), "training_result_sha256": digest(result_path),
                         "model_outputs_generated": False, "optimizer_steps": 0})


def check_final_arms(root):
    p, h = check_locked(root)
    out = output(root)
    old_protocol, manifest, _, _ = critique.check_training(root)
    adapters = {}
    for condition in ["matched_teacher", "critique_sft"]:
        adapters[condition] = critique.check_adapter(root, condition, old_protocol, manifest)
        record = load_json(out / f"{condition}_training_record.json")
        reload = load_json(out / f"{condition}_reload.json")
        result_path = Path(root) / "student_training_v3" / condition / "training_result.json"
        result = load_json(result_path)
        validate_training_result(result, condition, manifest["source_ids"])
        if (record["source_training_result_sha256"] != digest(result_path) or record["result"] != result
                or record["condition"] != condition or record["heldout_sha256"] != digest(out / "heldout.json")
                or record["base_tensor_values_unchanged"] is not True
                or record["base_parameter_fingerprint_before"] != record["base_parameter_fingerprint_after"]
                or record["all_original_base_parameter_tensors_verified"] <= 0
                or reload["condition"] != condition or reload["training_result_sha256"] != digest(result_path)
                or reload["passed"] is not True or reload["adapter_tensors_verified"] <= 0
                or reload["model_outputs_generated"] is not False or reload["optimizer_steps"] != 0):
            raise RuntimeError("Both fixed final matched arms must be saved and independently reloaded before testing")
    return p, h, adapters


def validate_saved_prefix(rows, samples, config):
    expected_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if (len(rows) > len(samples) or [row["sample_key"] for row in rows] != [row["sample_key"] for row in samples[:len(rows)]]
            or len({row["sample_key"] for row in rows}) != len(rows)):
        raise RuntimeError("Saved evaluation is not an intact success prefix")
    for row, source in zip(rows, samples):
        if (row["request_status"] != "success" or row["source_id"] != source["source_id"]
                or row["source_dataset"] != source["source_dataset"] or row["question_sha256"] != source["question_sha256"]
                or row["condition"] != config["condition"] or row["protocol_sha256"] != config["protocol_sha256"]
                or row["heldout_sha256"] != config["heldout_sha256"]
                or row["matched_result_sha256"] != config["matched_result_sha256"]
                or row["configuration_sha256"] != expected_hash):
            raise RuntimeError("Saved primary output provenance differs from the fixed question, condition or final weights")


def evaluate(root, condition, continue_missing=False):
    p, h, adapters = check_final_arms(root)
    if condition not in CONDITIONS:
        raise ValueError("Unknown primary evaluation condition")
    out = output(root) / "evaluation"
    if out.is_symlink():
        raise RuntimeError("Unexpected evaluation output path")
    out.mkdir(exist_ok=True)
    raw_path = out / f"{condition}_raw.jsonl"
    attempt_path = out / f"{condition}_attempt.json"
    summary_path = out / f"{condition}_summary.json"
    if summary_path.exists():
        raise RuntimeError("Primary condition already complete; never regenerate")
    if raw_path.exists() and not attempt_path.exists():
        raise RuntimeError("A saved primary response has no original run witness; do not accept or resample it")
    if (attempt_path.exists() or raw_path.exists()) and not continue_missing:
        raise RuntimeError("Primary attempt exists; explicit continue-missing only")
    config = {"condition": condition, "protocol_sha256": digest(out.parent / "protocol.json"),
              "heldout_sha256": digest(out.parent / "heldout.json"), "generation": p["generation"],
              "matched_result_sha256": {c: digest(Path(root) / "student_training_v3" / c / "training_result.json") for c in adapters}}
    if attempt_path.exists():
        old = load_json(attempt_path)
        if any(old.get(k) != v for k, v in config.items()):
            raise RuntimeError("Primary continuation inputs/model changed")
    else:
        critique.create_json(attempt_path, {"created_at_utc": pilot.utc_now(), **config})
    rows = pilot.load_jsonl(raw_path) if raw_path.exists() else []
    validate_saved_prefix(rows, h["samples"], config)
    journal_path = out / f"{condition}_question_attempts.jsonl"
    journal = pilot.load_jsonl(journal_path) if journal_path.exists() else []
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if (len(journal) != len(rows) or [r["sample_key"] for r in journal] != [x["sample_key"] for x in rows]
            or any(r["configuration_sha256"] != config_hash for r in journal)):
        raise RuntimeError("An attempted original has no saved response; request review rather than resample")
    import torch
    from peft import PeftModel

    torch.manual_seed(42)
    model, tokenizer = training.load_base()
    if condition != "base":
        model = PeftModel.from_pretrained(model, adapters[condition], is_trainable=False, local_files_only=True)
    model.eval()
    model.requires_grad_(False)
    model.config.use_cache = True
    settings = {"max_new_tokens": 1536, "max_total_tokens": 4096}
    for sample in h["samples"][len(rows):]:
        messages = [{"role": "system", "content": pilot.SYSTEM_PROMPT}, {"role": "user", "content": sample["question"]}]
        pilot.append_jsonl(journal_path, {"sample_key": sample["sample_key"], "created_at_utc": pilot.utc_now(),
                                        "configuration_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()})
        row = critique.generate_record(model, tokenizer, sample, messages, settings, condition)
        row.update(sample_key=sample["sample_key"], condition=condition, subject=sample["subject"], level=sample["level"],
                   protocol_sha256=config["protocol_sha256"], heldout_sha256=config["heldout_sha256"],
                   matched_result_sha256=config["matched_result_sha256"], configuration_sha256=config_hash)
        pilot.append_jsonl(raw_path, row)
        rows.append(row)
        pilot.emit(stage="primary_original_saved", condition=condition, completed=len(rows), total=100)
    validate_saved_prefix(rows, h["samples"], config)
    if len(rows) != 100:
        raise RuntimeError("Primary evaluation did not save all 100 originals")
    critique.create_json(summary_path, {"samples": len(rows), "raw_sha256": digest(raw_path),
                         "strict_schema_valid": sum(r["schema_valid"] for r in rows), "truncated": sum(r["truncated"] for r in rows),
                         "completion_tokens": sum(r["completion_tokens"] for r in rows),
                         "generation_seconds_excluding_load": round(sum(r["elapsed_seconds"] for r in rows), 4),
                         "semantic_accuracy": None, "continued_from_saved_examples": len(journal)})
    check_final_arms(root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["freeze", "check", "backfill", "seal", "lock", "context-check", "train", "reload", "evaluate"])
    parser.add_argument("--condition", choices=list(CONDITIONS))
    parser.add_argument("--continue-missing", action="store_true")
    args = parser.parse_args()
    if (args.phase in {"train", "reload", "evaluate"}) != (args.condition is not None):
        parser.error("--condition is required only for train/reload/evaluate")
    if args.continue_missing and args.phase != "evaluate":
        parser.error("--continue-missing only for evaluate")
    if args.phase in {"context-check", "train", "reload", "evaluate"} and sys.platform != "linux":
        raise RuntimeError("Use the authorized Linux GPU environment")
    actions = {"freeze": lambda: freeze(ROOT), "check": lambda: check_protocol(ROOT), "backfill": lambda: request_backfill(ROOT),
               "seal": lambda: seal(ROOT), "lock": lambda: lock(ROOT), "context-check": lambda: context_check(ROOT),
               "train": lambda: train_once(ROOT, args.condition), "reload": lambda: reload_adapter(ROOT, args.condition),
               "evaluate": lambda: evaluate(ROOT, args.condition, args.continue_missing)}
    actions[args.phase]()


if __name__ == "__main__":
    main()
