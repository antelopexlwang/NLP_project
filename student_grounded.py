import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import stat

import modeling_pilot as pilot
from student_critique import generate_record
from student_train import load_base

ROOT = Path(__file__).resolve().parent
DIRECTORY = "student_training_v7"
NATIVE_SALT = "grounded-v7-native-20261202:"
ORDER_SALT = "grounded-v7-generation:"
BLIND_SALT = "grounded-v7-review:"
CONDITIONS = ("direct", "summary", "grounded")
SETTINGS = {"max_new_tokens": 1024, "max_total_tokens": 4096}
NOTES_TOKENS = 384
SEED = 42
DEPENDS = ("student_grounded.py", "modeling_pilot.py", "student_critique.py", "student_train.py", "student_setup.py")
NOTES_CORE = (
    "Read this mathematical scenario and make concise notes for a later modeling step, not a solution. "
    "Collect the objects and their roles, units and given values, domains and constraints, quantifiers, "
    "operation order, and the exact quantity and answer form requested. Preserve ambiguity. Record only "
    "what is stated or mathematically required by the text. Do not calculate or give any answer. "
)
NOTES_PROMPTS = {
    "summary": NOTES_CORE + "Return a compact free-form summary of the useful information.",
    "grounded": NOTES_CORE + (
        "Visit every numbered span in order. Write exactly one short line per span, starting with its "
        "identifier and a vertical bar, for example S01 | age of the first person, in years. Bind the "
        "facts to the relevant entities, states or time points and note which constraints apply to "
        "which variables. If the span has no mathematical content, write its identifier and 'none'. "
        "If a definition is missing, write what is unclear rather than completing it from intuition. "
        "Do not add a general summary or repeat a span."
    ),
}
FINAL_SUFFIX = (
    " The user message may include fallible preparatory notes. The original scenario is authoritative; "
    "retain every necessary stated condition and the exact target, correct unsupported notes, and use "
    "a standard mathematical convention only when justified. Do not include the notes, span identifiers, "
    "or solutions in the final four-field JSON."
)
SOURCE_FILE = "ContextMATH/data/MATH-500/SG.jsonl"
INPUT_NAMES = (
    SOURCE_FILE, "day1_selection.json", "modeling_challenge_selection.json", "modeling_eval50_selection.json",
    "student_training_v2/holdout_quality_review.json", "student_training_v2/protocol.json", "student_training_v2/heldout.json",
    "modeling_primary/heldout.json", "modeling_primary/candidate_inputs.json",
)
STAGES = {"direct": ("final",), "summary": ("notes", "final"), "grounded": ("notes", "final")}


def hash_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(text):
    text = re.sub(r"\\(?:left|right|[,!;])", "", text).replace("$", "")
    return re.sub(r"\d+(?:\.\d+)?", "N", "".join(text.casefold().split()))


def source_samples(root):
    old = load(root / "student_training_v2/heldout.json")
    old_ids = {row["source_id"] for row in old["samples"]}
    prior = load(root / "student_training_v2/protocol.json")
    qa = root / "student_training_v2/holdout_quality_review.json"
    if digest(qa) != old["quality_review_sha256"] or digest(root / INPUT_NAMES[5]) != old["protocol_sha256"]:
        raise RuntimeError("Existing SG source review integrity mismatch")
    selected = {row["source_id"] for row in load(qa)["samples"] if row["decision"] == "accept"} - old_ids
    forbidden = set(prior["excluded_source_ids"]) | old_ids | set(prior["training_ids"]) | set(prior["development_ids"])
    eval50 = load(root / "modeling_eval50_selection.json")
    for group in eval50["original_alias_groups"]:
        forbidden.update([group["representative_source_id"], *group["alias_source_ids"]])
    for path in ("day1_selection.json", "modeling_challenge_selection.json", "modeling_eval50_selection.json"):
        forbidden.update(row["source_id"] for row in load(root / path)["samples"])
    if len(selected) != 11 or selected & forbidden:
        raise RuntimeError("Unexpected SG reserve coverage or overlap")
    sg = {row["id"]: row for row in pilot.load_jsonl(root / SOURCE_FILE)}
    source_dataset = old["source_dataset"]
    sg_rows = [{"sample_key": f"{source_dataset}#{i}", "source_dataset": source_dataset,
                "source_id": i, "stratum": "SG reserve", "question": sg[i]["question"]} for i in sorted(selected)]
    primary = root / "modeling_primary"
    native_holdout = load(primary / "heldout.json")
    prior_native_keys = {row["sample_key"] for row in native_holdout["samples"]}
    native_templates = {normalize(row["question"]) for row in native_holdout["samples"]}
    if any(normalize(sg[i]["ori_question"]) in native_templates for i in selected):
        raise RuntimeError("SG reserve shares a mother problem with the previous native holdout")
    sg_templates = {normalize(row["ori_question"]) for row in sg.values()}
    if len({normalize(sg[i]["ori_question"]) for i in selected}) != len(selected):
        raise RuntimeError("Duplicate mother problem among SG reserve questions")
    approved = set()
    for name, sha in native_holdout["quality_review_files_sha256"].items():
        batch = primary / name
        if digest(batch) != sha:
            raise RuntimeError("Existing native source review integrity mismatch")
        content = load(batch)
        if content["candidate_inputs_sha256"] != digest(primary / "candidate_inputs.json"):
            raise RuntimeError("Existing native source candidates changed")
        approved.update(row["sample_key"] for row in content["samples"]
                        if row["decision"] == "accept" and row["task_style"] == "native_story")
    native_rows = [row for row in load(primary / "candidate_inputs.json")["samples"]
                   if row["sample_key"] in approved - prior_native_keys
                   and normalize(row["question"]) not in native_templates | sg_templates]
    native_rows.sort(key=lambda row: (hash_text(NATIVE_SALT + row["sample_key"]), row["sample_key"]))
    native = []
    for row in native_rows:
        template = normalize(row["question"])
        if template in native_templates:
            continue
        native_templates.add(template)
        native.append({**{field: row[field] for field in ("sample_key", "source_dataset", "source_id", "question")},
                       "stratum": "Native story"})
        if len(native) == 10:
            break
    if len(native) != 10:
        raise RuntimeError("Not enough unused native story candidates")
    return sg_rows + native


def spell_out_spans(question):
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"($\\])|\n[ \t]*\n+", question.strip())
    return [(f"S{i:02d}", piece) for i, piece in enumerate((p for p in pieces if p), 1)]


def messages_for(row, condition, stage, notes=None):
    question = row["question"]
    if condition == "direct" and stage == "final" and notes is None:
        return [{"role": "system", "content": pilot.SYSTEM_PROMPT}, {"role": "user", "content": question}]
    if condition not in NOTES_PROMPTS or stage not in STAGES[condition]:
        raise ValueError("Unknown experimental phase")
    if stage == "notes" and notes is None:
        numbered = "\n".join(f"{tag} | {text}" for tag, text in spell_out_spans(question))
        return [{"role": "system", "content": NOTES_PROMPTS[condition]},
                {"role": "user", "content": "Original scenario:\n" + numbered}]
    if stage == "final" and isinstance(notes, str):
        return [{"role": "system", "content": pilot.SYSTEM_PROMPT + FINAL_SUFFIX},
                {"role": "user", "content": "Original scenario:\n" + question + "\n\nUnverified preparatory notes:\n" + notes}]
    raise ValueError("The final model must use its own preceding notes")


def schedule(samples):
    plan = []
    for row in samples:
        key = row["sample_key"]
        conditions = sorted(CONDITIONS, key=lambda value: hash_text(ORDER_SALT + key + value))
        plan.extend((key, condition, stage) for condition in conditions for stage in STAGES[condition])
    return plan


def freeze(root):
    out = root / DIRECTORY
    if out.is_symlink() or (out.exists() and any(out.iterdir())):
        raise RuntimeError("Existing pilot records may not be overwritten")
    samples = source_samples(root)
    review_paths = sorted((root / "modeling_primary").glob("quality_review_batch*.json"))
    snapshot = {name: digest(root / name) for name in INPUT_NAMES + DEPENDS}
    snapshot.update({path.relative_to(root).as_posix(): digest(path) for path in review_paths})
    identities = {row["sample_key"] for row in samples}
    questions = {hash_text(row["question"]) for row in samples}
    previous_outputs = 0
    for directory in ("pilot_modeling", "modeling_challenge", "modeling_compositional", "modeling_eval50", "downstream_eval50",
                      "student_training_v2", "student_training_v3", "student_training_v4", "student_training_v5", "modeling_primary/evaluation"):
        for path in (root / directory).rglob("*.jsonl"):
            if not ("raw" in path.stem or "baseline" in path.stem):
                continue
            for row in pilot.load_jsonl(path):
                if row.get("sample_key") in identities or row.get("question_sha256") in questions:
                    raise RuntimeError("Previously saved output found for an intended pilot question")
                previous_outputs += 1
    out.mkdir(exist_ok=True)
    protocol = {"schema_version": 1, "frozen_before_generation": True, "model_id": pilot.MODEL_ID,
                "conditions": list(CONDITIONS), "seed": SEED, "settings": SETTINGS, "notes_tokens": NOTES_TOKENS,
                "maximum_calls": len(schedule(samples)), "primary_comparison": ["summary", "grounded"],
                "exploratory_control": "direct baseline uses only one generation; summary has the same two stages and caps as grounded",
                "native_sampling": "first 10 previously source-reviewed native stories in the fixed hash order after duplicate checks",
                "sg_sampling": "all 11 source-reviewed reserve originals not included in the prior 80-question holdout",
                "native_salt": NATIVE_SALT, "blind_salt": BLIND_SALT, "notes_prompts": NOTES_PROMPTS,
                "final_system_prompt": pilot.SYSTEM_PROMPT, "final_suffix": FINAL_SUFFIX,
                "provenance_sha256": snapshot, "previous_output_identity_records_checked": previous_outputs,
                "no_model_training": True, "paid_api_calls": 0, "source_answers_used": False,
                "rubric": {
                    "scope": "Use only the question and frozen source audit, never a solved final answer or another model output as gold.",
                    "pass": "The four parts capture an equivalent mathematical task or a demonstrably equivalent target projection; alternative correct formulations count.",
                    "fail": "A changed constraint, omitted necessary condition, unsupported premise, inconsistent variable/state, or changed target makes the modeled task inequivalent.",
                    "uncertain": "Equivalence cannot be established, including any predeclared source ambiguity/mismatch; apply source uncertainty to all three outputs.",
                    "separate": "Record JSON validity, truncation, and unsolicited problem-specific computation separately from semantic status. No completion is retried or selected after inference.",
                }, "samples": samples}
    pilot.create_json(out / "protocol.json", protocol)
    pilot.emit(stage="grounded_pilot_frozen", samples=len(samples), maximum_calls=protocol["maximum_calls"])


def read_protocol(root):
    value = load(root / DIRECTORY / "protocol.json")
    if (value["settings"] != SETTINGS or value["notes_tokens"] != NOTES_TOKENS or value["seed"] != SEED
            or value["notes_prompts"] != NOTES_PROMPTS or value["final_system_prompt"] != pilot.SYSTEM_PROMPT
            or value["final_suffix"] != FINAL_SUFFIX or value["conditions"] != list(CONDITIONS)
            or value["model_id"] != pilot.MODEL_ID or value["maximum_calls"] != 105):
        raise RuntimeError("Pilot settings do not match the frozen implementation")
    samples = value["samples"]
    if (len(samples) != 21 or len({row["sample_key"] for row in samples}) != 21
            or any(set(row) != {"sample_key", "source_dataset", "source_id", "question", "stratum"} for row in samples)):
        raise RuntimeError("Unexpected question set or answer-bearing fields")
    return value


def source_audit(root, protocol):
    out = root / DIRECTORY
    data = load(out / "source_review.json")
    if data["protocol_sha256"] != digest(out / "protocol.json") or data["source_answers_used"] is not False:
        raise RuntimeError("Source review does not match this protocol")
    rows = data["samples"]
    keys = {(r["stratum"], r["source_id"]) for r in protocol["samples"]}
    if len(rows) != len(keys) or {(r["stratum"], r["source_id"]) for r in rows} != keys:
        raise RuntimeError("Source review does not cover the frozen originals exactly once")
    if any(row["status"] not in {"consistent", "ambiguous", "mismatch"} or not row["reason"].strip() for row in rows):
        raise RuntimeError("Invalid source criterion")
    return {(r["stratum"], r["source_id"]): r for r in rows}


def event_key(row):
    return row["sample_key"], row["condition"], row["phase"]


def read_results(out, protocol):
    results_path = out / "raw.jsonl"
    rows = pilot.load_jsonl(results_path) if results_path.is_file() else []
    plan = schedule(protocol["samples"])
    if [event_key(row) for row in rows] != plan[:len(rows)] or len(rows) > len(plan):
        raise RuntimeError("Saved results are not the exact frozen schedule prefix")
    saved = {}
    source = {row["sample_key"]: row for row in protocol["samples"]}
    for item in rows:
        key, condition, stage = event_key(item)
        notes = saved.get((key, condition, "notes"), {}).get("raw_output") if stage == "final" else None
        expected = hash_text(json.dumps(messages_for(source[key], condition, stage, notes), ensure_ascii=False))
        if (item["messages_sha256"] != expected or item["question_sha256"] != hash_text(source[key]["question"])
                or item["request_status"] != "success" or item["parameters_updated"] is not False):
            raise RuntimeError("Saved result does not match the input and phase")
        saved[key, condition, stage] = item
    return saved


def run(root):
    import fcntl
    import torch

    out = root / DIRECTORY
    protocol = read_protocol(root)
    source_audit(root, protocol)
    with (out / "generation.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for file in DEPENDS:
            if digest(root / file) != protocol["provenance_sha256"][file]:
                raise RuntimeError("Base inference dependency does not match the frozen file: " + file)
        if any((out / name).exists() for name in ("attempt.json", "events.jsonl", "raw.jsonl", "generation_result.json")):
            raise RuntimeError("A pilot attempt already exists. Do not resample any saved or pending input.")
        plan = schedule(protocol["samples"])
        pilot.create_json(out / "attempt.json", {"protocol_sha256": digest(out / "protocol.json"),
                                                "source_review_sha256": digest(out / "source_review.json"),
                                                "started_at": pilot.utc_now()})
        torch.manual_seed(SEED)
        model, tokenizer = load_base()
        model.eval()
        model.requires_grad_(False)
        by_key = {row["sample_key"]: row for row in protocol["samples"]}
        saved = {}
        for index, (key, condition, stage) in enumerate(plan, 1):
            row = by_key[key]
            notes = saved.get((key, condition, "notes"), {}).get("raw_output") if stage == "final" else None
            messages = messages_for(row, condition, stage, notes)
            pilot.append_jsonl(out / "events.jsonl", {"sample_key": key, "condition": condition, "phase": stage})
            settings = {**SETTINGS, "max_new_tokens": NOTES_TOKENS} if stage == "notes" else SETTINGS
            result = generate_record(model, tokenizer, row, messages, settings, f"v7_{condition}_{stage}")
            result.update(sample_key=key, condition=condition, phase=stage)
            pilot.append_jsonl(out / "raw.jsonl", result)
            saved[key, condition, stage] = result
            pilot.emit(stage="grounded_pilot_generation", completed=index, total=len(plan))
        pilot.create_json(out / "generation_result.json", {"calls": len(plan), "raw_sha256": digest(out / "raw.jsonl"),
                                                            "optimizer_steps": 0, "finished_at": pilot.utc_now()})


def blind_payload(root, protocol, saved):
    audit = source_audit(root, protocol)
    rows = []
    mapping = {}
    for index, row in enumerate(protocol["samples"], 1):
        item = f"Q{index:02d}"
        key = row["sample_key"]
        order = sorted(CONDITIONS, key=lambda c: hash_text(BLIND_SALT + key + c))
        mapping[item] = dict(zip("ABC", order))
        outputs = {label: saved[key, condition, "final"]["raw_output"] for label, condition in mapping[item].items()}
        rows.append({"item": item, "question": row["question"],
                     "source_review": audit[row["stratum"], row["source_id"]], "outputs": outputs})
    return rows, mapping


def anonymize(root):
    out = root / DIRECTORY
    protocol = read_protocol(root)
    saved = read_results(out, protocol)
    generation = load(out / "generation_result.json")
    attempt = load(out / "attempt.json")
    events = pilot.load_jsonl(out / "events.jsonl")
    if (len(saved) != protocol["maximum_calls"] or len(events) != len(saved)
            or generation["calls"] != len(saved) or generation["optimizer_steps"] != 0
            or generation["raw_sha256"] != digest(out / "raw.jsonl")
            or [event_key(row) for row in events] != schedule(protocol["samples"])
            or attempt["protocol_sha256"] != digest(out / "protocol.json")
            or attempt["source_review_sha256"] != digest(out / "source_review.json")):
        raise RuntimeError("Attempt, inputs, events and results are not one complete pilot")
    rows, _ = blind_payload(root, protocol, saved)
    pilot.create_json(out / "anonymous_outputs.json", {"raw_sha256": generation["raw_sha256"], "samples": rows})


def note_span_coverage(question, notes):
    expected = {tag for tag, _ in spell_out_spans(question)}
    seen = Counter(re.findall(r"(?m)^\s*(S\d{2,})\s*\|\s*\S", notes))
    return {"spans": len(expected), "covered": len(expected & seen.keys()),
            "complete_once": (expected == seen.keys() and all(n == 1 for n in seen.values()))}


def paired_counts(before, after):
    before, after = list(before), list(after)
    if len(before) != len(after):
        raise ValueError("Comparison must pair originals")
    counts = Counter(zip(before, after))
    repaired, regressed = counts["fail", "pass"], counts["pass", "fail"]
    discordant = repaired + regressed
    p = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(repaired, regressed) + 1)) / 2**discordant)
    return {"transitions": {f"{a}_to_{b}": n for (a, b), n in sorted(counts.items())},
            "repaired_fail_to_pass": repaired, "regressed_pass_to_fail": regressed,
            "exact_mcnemar_p_excluding_uncertain": p, "matched_decidable": sum(n for pair, n in counts.items() if "uncertain" not in pair)}


def summarize(root):
    out = root / DIRECTORY
    protocol = read_protocol(root)
    saved = read_results(out, protocol)
    rows, mapping = blind_payload(root, protocol, saved)
    if rows != load(out / "anonymous_outputs.json")["samples"]:
        raise RuntimeError("Reviewed text differs from the saved anonymous outputs")
    review_files = sorted(out.glob("review_batch*.json"))
    reviews = {}
    for path in review_files:
        batch = load(path)
        if (batch["anonymous_outputs_sha256"] != digest(out / "anonymous_outputs.json")
                or batch.get("condition_labels_seen") is not False or batch.get("source_answers_used") is not False):
            raise RuntimeError("Blind review was not made on this anonymous output artifact")
        for row in batch["samples"]:
            key = (row["item"], row["label"])
            if key in reviews or row["status"] not in {"pass", "fail", "uncertain"} or not row["reason"].strip():
                raise RuntimeError("Duplicate or invalid semantic decision")
            reviews[key] = row
    required = {(row["item"], label) for row in rows for label in "ABC"}
    if reviews.keys() != required:
        raise RuntimeError("Blind review does not cover all final saved outputs")
    status = defaultdict(dict)
    errors = defaultdict(Counter)
    strata = defaultdict(Counter)
    for row in rows:
        item = row["item"]
        same_text = {}
        for label, text in row["outputs"].items():
            verdict = reviews[item, label]
            c = mapping[item][label]
            decision = verdict["status"]
            if row["source_review"]["status"] != "consistent" and decision != "uncertain":
                raise RuntimeError("Source uncertainty must affect every condition")
            if same_text.setdefault(text, decision) != decision:
                raise RuntimeError("Identical outputs on the same original must receive the same semantic decision")
            status[c][item] = decision
            strata[row["source_review"]["stratum"], c][decision] += 1
            if decision == "fail":
                errors[c].update(verdict["error_types"])
    technical = {}
    for c in CONDITIONS:
        values = [row for row in saved.values() if row["condition"] == c]
        final = [row for row in values if row["phase"] == "final"]
        technical[c] = {"calls": len(values), "prompt_tokens_sum": sum(row["prompt_tokens"] for row in values),
                        "completion_tokens_sum": sum(row["completion_tokens"] for row in values),
                        "inference_seconds_sum": round(sum(row["elapsed_seconds"] for row in values), 3),
                        "valid_final_json": sum(row["schema_valid"] for row in final),
                        "final_truncations": sum(row["truncated"] for row in final),
                        "note_truncations": sum(row["truncated"] for row in values if row["phase"] == "notes"),
                        "unsolicited_computation": sum(reviews[item, label]["unsolicited_computation"]
                                                       for item, labels in mapping.items() for label, arm in labels.items() if arm == c)}
    comparisons = {}
    for b, a in [("summary", "grounded"), ("direct", "grounded"), ("direct", "summary")]:
        items = [row["item"] for row in rows]
        comparisons[f"{a}_minus_{b}"] = paired_counts([status[b][i] for i in items], [status[a][i] for i in items])
    coverage = [note_span_coverage(row["question"], saved[row["sample_key"], "grounded", "notes"]["raw_output"])
                for row in protocol["samples"]]
    result = {"semantic_counts": {c: dict(Counter(v.values())) for c, v in status.items()},
              "grounded_note_span_coverage_not_semantic": {"complete_once": sum(x["complete_once"] for x in coverage),
                                                           "covered": sum(x["covered"] for x in coverage),
                                                           "total": sum(x["spans"] for x in coverage)},
              "stratified_counts": {f"{s}/{c}": dict(v) for (s, c), v in strata.items()},
              "source_counts": dict(Counter(row["source_review"]["status"] for row in rows)),
              "error_counts_on_failed_outputs": {c: dict(errors[c]) for c in CONDITIONS},
              "technical_counts": technical, "comparisons": comparisons,
              "items": {row["item"]: {c: status[c][row["item"]] for c in CONDITIONS} for row in rows},
              "review_sha256": {path.name: digest(path) for path in review_files},
              "review_is_assistant_not_independent_human_gold": True, "optimizer_steps": 0, "paid_api_calls": 0}
    pilot.create_json(out / "summary.json", result)
    pilot.emit(**result)


def remote_run(root):
    from student_training_v6 import remote_runner as remote

    protocol = read_protocol(root)
    source_audit(root, protocol)
    out = root / DIRECTORY
    if any((out / name).exists() for name in ("attempt.json", "raw.jsonl", "generation_result.json")):
        raise RuntimeError("Existing local pilot attempt; use pull, not a new run")
    with remote.connect() as transport:
        sftp = transport.open_sftp_client()
        remote.verify_protected(sftp)
        destination = remote.REMOTE / DIRECTORY
        if not stat.S_ISDIR(sftp.lstat(str(remote.REMOTE)).st_mode):
            raise RuntimeError("The verified server workspace is not a directory")
        if digest(root / DEPENDS[0]) != protocol["provenance_sha256"][DEPENDS[0]]:
            raise RuntimeError("Local implementation changed after sealing")
        for name in DEPENDS[1:]:
            with sftp.open(str(remote.REMOTE / name), "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != protocol["provenance_sha256"][name]:
                    raise RuntimeError("Frozen remote dependency changed: " + name)
        sftp.mkdir(str(destination))
        for name, target in ((DEPENDS[0], destination / DEPENDS[0]), (f"{DIRECTORY}/protocol.json", destination / "protocol.json"),
                             (f"{DIRECTORY}/source_review.json", destination / "source_review.json")):
            content = (root / name).read_bytes()
            with sftp.open(str(target), "wx") as f:
                f.write(content)
            with sftp.open(str(target), "rb") as f:
                if f.read() != content:
                    raise RuntimeError("Failed to verify upload: " + name)
        command = (f"cd {shlex.quote(str(remote.REMOTE))} && PYTHONPATH={shlex.quote(str(remote.REMOTE))} "
                   f"{shlex.quote(remote.PYTHON)} -B {shlex.quote(str(destination / DEPENDS[0]))} run")
        try:
            remote.execute(transport, command)
        finally:
            pull_results(root, sftp, destination)
        remote.verify_protected(sftp)


def pull_results(root, sftp, destination):
    out = root / DIRECTORY
    for name in ("attempt.json", "events.jsonl", "raw.jsonl", "generation_result.json"):
        try:
            with sftp.open(str(destination / name), "rb") as f:
                data = f.read()
        except FileNotFoundError:
            continue
        local = out / name
        if local.exists():
            if local.read_bytes() != data:
                raise RuntimeError("Remote record differs from locally collected bytes: " + name)
        else:
            with local.open("xb") as f:
                f.write(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("freeze", "run", "remote-run", "pull", "anonymize", "summarize"))
    phase = parser.parse_args().phase
    if phase == "pull":
        from student_training_v6 import remote_runner as remote

        with remote.connect() as transport:
            sftp = transport.open_sftp_client()
            with sftp.open(str(remote.REMOTE / DIRECTORY / "generation_result.json"), "rb"):
                pass
            pull_results(ROOT, sftp, remote.REMOTE / DIRECTORY)
        return
    root = ROOT.parent if ROOT.name == DIRECTORY else ROOT
    {"freeze": freeze, "run": run, "remote-run": remote_run, "anonymize": anonymize, "summarize": summarize}[phase](root)


if __name__ == "__main__":
    main()
