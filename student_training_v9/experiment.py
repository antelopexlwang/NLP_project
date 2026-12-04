import argparse
import json
from collections import Counter
from pathlib import Path
import shlex
import stat
import sys


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = "student_training_v9"
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import student_grounded as grounded
import student_verified as verifier

PILOT = grounded.pilot
FILES = ("attempt.json", "events.jsonl", "raw.jsonl", "generation_result.json")
INPUT_FIELDS = {"sample_key", "source_dataset", "source_id", "question"}
SOURCE_DATASET = "finite-event-challenge-v9"
CHALLENGES = ("challenge_a.json", "challenge_b.json")
SCRIPT = DIRECTORY + "/experiment.py"
COMPILER = "student_verified.py"
SETTINGS = {"max_new_tokens": 1024, "max_total_tokens": 4096}
SEED = 42


def source_challenges(out):
    rows = []
    for author, filename in zip("AB", CHALLENGES):
        data = grounded.load(out / filename)
        if data["origin"] != "independent newly authored synthetic stress questions; no previous project problem reused":
            raise ValueError("Challenge provenance changed")
        keys = [f"{author}{i:02d}" for i in range(1, 13)]
        if [row["id"] for row in data["samples"]] != keys:
            raise ValueError("Wrong author block size or IDs")
        for i, row in enumerate(data["samples"]):
            if (set(row) != {"id", "kind", "design", "question", "reference"}
                    or row["kind"] not in {"card", "coin", "dice"}
                    or row["design"] != ("simple" if i < 8 else "negative_control")
                    or not all(isinstance(row[k], str) and row[k].strip() for k in ("question", "reference"))):
                raise ValueError("Challenge row is not in the frozen answer-free schema")
            rows.append(row)
    if len({row["question"] for row in rows}) != len(rows):
        raise ValueError("Duplicate authored questions")
    return rows


def unseen_coverage(root):
    import pyarrow.parquet as pq
    import student_replication as prior

    primary = root / "modeling_primary"
    manifest = grounded.load(primary / "source_manifest.json")
    blocked = set()
    for name in ("modeling_primary/candidate_inputs.json", "student_training_v7/protocol.json"):
        blocked.update(prior.original_group(r["question"]) for r in grounded.load(root / name)["samples"])
    older = grounded.load(root / "student_training_v8/candidates.json")
    for cohort in ("native", "aime"):
        blocked.update(r["input"]["original_group_sha256"] for r in older[cohort])
    for name in (grounded.SOURCE_FILE, *grounded.load(root / "student_training_v3/protocol.json")["source_files_sha256"]):
        blocked.update(prior.original_group(r["ori_question"]) for r in PILOT.load_jsonl(root / name))
    counts = Counter()
    hits = Counter()
    for entry in manifest["files"]:
        source = root / entry["local_file"]
        if grounded.digest(source) != entry["sha256"]:
            raise ValueError("Frozen public source shard changed")
        for row in pq.read_table(source, columns=["problem", "type"]).to_pylist():
            name = prior.original_group(row["problem"])
            if name in blocked:
                continue
            blocked.add(name)
            counts[row["type"]] += 1
            if verifier.compile_question(row["problem"]) is not None:
                hits[row["type"]] += 1
    return blocked, {"pool": "Original MATH test problems; remove old ContextMATH mother problems, primary candidates, V7/V8 candidates, and number-normalized duplicates.",
                     "project_fresh_normalized_groups": sum(counts.values()), "screened_by_subject": dict(counts),
                     "configured_route_matches": sum(hits.values()), "matches_by_subject": dict(hits),
                     "source_columns_read": ["problem", "type"], "model_predictions_generated": 0,
                     "source_quality_rescreened": False}


def project_row(row):
    return {"sample_key": f"{SOURCE_DATASET}#{row['id']}", "source_dataset": SOURCE_DATASET,
            "source_id": row["id"], "question": row["question"]}


def freeze(root):
    import student_replication as prior

    out = root / DIRECTORY
    if out.is_symlink() or any((out / n).exists() for n in (*FILES, "protocol.json")):
        raise RuntimeError("An experiment already exists; no replacement allowed")
    authors = source_challenges(out)
    keys, coverage = unseen_coverage(root)
    groups = {prior.original_group(r["question"]) for r in authors}
    if len(groups) != len(authors) or groups & keys:
        raise RuntimeError("Challenge coincides with a previous normalized problem")
    rows = sorted((project_row(r) for r in authors), key=lambda r: grounded.hash_text("v9-model-order:" + r["sample_key"]))
    older = grounded.load(root / "student_training_v8/final_summary.json")
    for name, digest in (("protocol.json", older["protocol_sha256"]), ("raw.jsonl", older["raw_sha256"])):
        if grounded.digest(root / "student_training_v8" / name) != digest:
            raise RuntimeError("Old V8 evidence changed")
    checked = prior.historical_exposure_check(root, rows)
    previous_questions = {grounded.hash_text(row['question']) for row in rows}
    if any(r["question_sha256"] in previous_questions for r in PILOT.load_jsonl(root / "student_training_v8/raw.jsonl")):
        raise RuntimeError("Previously saved V8 question reached the challenge")
    names = (SCRIPT, COMPILER, *grounded.DEPENDS)
    protocol = {"schema_version": 1, "fragment": verifier.FRAGMENT, "model": PILOT.MODEL_ID,
                "seed": SEED, "settings": SETTINGS, "calls": len(rows),
                "direct_system_prompt": PILOT.SYSTEM_PROMPT, "freeze_precedes_inference": True,
                "challenged_system": "Use the typed renderer only after full-question compilation; otherwise return the exact direct output. No extra model call.",
                "question_source": "24 author-generated stress cases, distinct from earlier project problems. All cases run regardless of route and accuracy; this is not a natural benchmark gain estimate.",
                "review": "Compare mathematical experiment, sample space, event, and answer form. Labels are masked; score copies identically. If source is insufficient, retain uncertainty in both arms. No numerical target answer for input or review.",
                "dependencies": {f: grounded.digest(root / f) for f in names},
                "challenge_hashes": {f: grounded.digest(out / f) for f in CHALLENGES},
                "prior_output_identity_rows_checked": checked + older["costs"]["direct"]["calls"] + older["costs"]["summary"]["calls"],
                "natural_coverage_screen": coverage, "samples": rows}
    PILOT.create_json(out / "protocol.json", protocol)
    PILOT.emit(stage="verified_protocol_frozen", calls=len(rows), natural_coverage=coverage)


def read_protocol(root):
    out = root / DIRECTORY
    p = grounded.load(out / "protocol.json")
    rows = p["samples"]
    if (p["fragment"] != verifier.FRAGMENT or p["model"] != PILOT.MODEL_ID or p["settings"] != SETTINGS or p["seed"] != SEED
            or p["direct_system_prompt"] != PILOT.SYSTEM_PROMPT or p["freeze_precedes_inference"] is not True
            or len(rows) != 24 or p["calls"] != len(rows) or len({row["sample_key"] for row in rows}) != len(rows)
            or any(set(row) != INPUT_FIELDS or row["source_dataset"] != SOURCE_DATASET
                   or row["sample_key"] != f"{SOURCE_DATASET}#{row['source_id']}" for row in rows)):
        raise RuntimeError("V9 protocol or answer-free input schema differs")
    for name in (SCRIPT, COMPILER, *grounded.DEPENDS):
        path = Path(verifier.__file__).resolve() if name == COMPILER else root / name
        if grounded.digest(path) != p["dependencies"][name]:
            raise RuntimeError("Frozen implementation differs: " + name)
    return p


def messages(row):
    return grounded.messages_for(row, "direct", "final")


def input_event(row):
    return {"sample_key": row["sample_key"], "question_sha256": grounded.hash_text(row["question"]),
            "messages_sha256": grounded.hash_text(json.dumps(messages(row), ensure_ascii=False))}


def records(out, protocol):
    def read(name):
        path = out / name
        return PILOT.load_jsonl(path) if path.exists() else []

    all_rows = read("raw.jsonl")
    expected = [input_event(r) for r in protocol["samples"][:len(all_rows)]]
    if read("events.jsonl") != expected or len(expected) != len(all_rows):
        raise RuntimeError("An attempted call is missing or divergent; never resample it")
    for raw, per_call, row in zip(all_rows, expected, protocol["samples"]):
        if ({k: raw[k] for k in per_call} != per_call or raw["source_dataset"] != row["source_dataset"]
                or raw["source_id"] != row["source_id"] or raw["request_status"] != "success"
                or raw["parameters_updated"] is not False or raw["stage"] != "v9_direct"
                or not 0 <= raw["completion_tokens"] <= SETTINGS["max_new_tokens"]
                or not 0 < raw["prompt_tokens"] <= SETTINGS["max_total_tokens"] - SETTINGS["max_new_tokens"]):
            raise RuntimeError("Saved call differs from its prompt, generator, or budget")
    return all_rows


def run(root):
    import fcntl
    import torch

    out = root / DIRECTORY
    protocol = read_protocol(root)
    with (out / "generation.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "generation_result.json").exists():
            raise RuntimeError("Completed run must not be restarted")
        previous = records(out, protocol)
        witness = out / "attempt.json"
        current_digest = grounded.digest(out / "protocol.json")
        if witness.exists():
            if grounded.load(witness)["protocol_sha256"] != current_digest:
                raise RuntimeError("Existing attempt differs from the frozen experiment")
        elif previous:
            raise RuntimeError("Missing original attempt")
        else:
            PILOT.create_json(witness, {"protocol_sha256": current_digest, "started_at": PILOT.utc_now()})
        if len(previous) < protocol["calls"]:
            torch.manual_seed(SEED)
            model, tokenizer = grounded.load_base()
            model.eval().requires_grad_(False)
            for index, row in enumerate(protocol["samples"][len(previous):], len(previous) + 1):
                PILOT.append_jsonl(out / "events.jsonl", input_event(row))
                result = grounded.generate_record(model, tokenizer, row, messages(row), SETTINGS, "v9_direct")
                result["sample_key"] = row["sample_key"]
                PILOT.append_jsonl(out / "raw.jsonl", result)
                PILOT.emit(stage="v9_baseline_saved", completed=index, total=protocol["calls"])
        if len(records(out, protocol)) != protocol["calls"]:
            raise RuntimeError("Generation did not finish")
        PILOT.create_json(out / "generation_result.json", {"calls": protocol["calls"], "optimizer_steps": 0,
                          "raw_sha256": grounded.digest(out / "raw.jsonl"), "events_sha256": grounded.digest(out / "events.jsonl")})


def remote(root, pull_only=False):
    import student_replication as prior
    from student_training_v6 import remote_runner

    p = read_protocol(root)
    out = root / DIRECTORY
    dest = remote_runner.REMOTE / DIRECTORY
    with remote_runner.connect() as transport, transport.open_sftp_client() as sftp:
        remote_runner.verify_protected(sftp)
        if not pull_only:
            if any((out / name).exists() for name in FILES):
                raise RuntimeError("Local experiment results already present; use pull only")
            try:
                info = sftp.lstat(str(dest))
            except FileNotFoundError:
                sftp.mkdir(str(dest))
            else:
                if not stat.S_ISDIR(info.st_mode):
                    raise RuntimeError("Unexpected experiment directory")
            for path in (root / COMPILER, root / SCRIPT, out / "protocol.json"):
                prior.upload_once(sftp, dest / path.name, path.read_bytes())
            if "generation_result.json" not in sftp.listdir(str(dest)):
                workspace = shlex.quote(str(remote_runner.REMOTE))
                python = shlex.quote(remote_runner.PYTHON)
                local_script = shlex.quote(str(dest / "experiment.py"))
                remote_runner.execute(transport, f"cd {workspace} && PYTHONPATH={workspace} {python} -B {local_script} run")
        with sftp.open(str(dest / "protocol.json"), "rb") as f:
            if f.read() != (out / "protocol.json").read_bytes():
                raise RuntimeError("Remote protocol differs from local protocol")
        with sftp.open(str(dest / "generation_result.json"), "rb") as f:
            if json.load(f)["calls"] != p["calls"]:
                raise RuntimeError("Missing complete generation witness")
        for name in FILES:
            with sftp.open(str(dest / name), "rb") as f:
                content = f.read()
            path = out / name
            if path.exists():
                if path.read_bytes() != content:
                    raise RuntimeError("Different local results; never overwrite")
            else:
                with path.open("xb") as f:
                    f.write(content)
        remote_runner.verify_protected(sftp)


def output_for(question, direct_text):
    answer = verifier.verified_model(question, lambda: direct_text)
    if isinstance(answer, str):
        return answer, False
    text = json.dumps(answer, ensure_ascii=False, indent=2)
    if not PILOT.inspect_output(text, "stop")["schema_valid"]:
        raise RuntimeError("Finite-event renderer changed the four-array interface")
    return text, True


def material(root):
    out = root / DIRECTORY
    p = read_protocol(root)
    for name in CHALLENGES:
        if grounded.digest(out / name) != p["challenge_hashes"][name]:
            raise RuntimeError("Author material changed before review")
    cases = {r["id"]: r for r in source_challenges(out)}
    if {r["source_id"]: r for r in p["samples"]} != {k: project_row(r) for k, r in cases.items()}:
        raise RuntimeError("Author material and generation question do not match")
    raw = records(out, p)
    done = grounded.load(out / "generation_result.json")
    if (done["calls"] != len(raw) or len(raw) != p["calls"] or done["optimizer_steps"] != 0
            or done["raw_sha256"] != grounded.digest(out / "raw.jsonl") or done["events_sha256"] != grounded.digest(out / "events.jsonl")
            or grounded.load(out / "attempt.json")["protocol_sha256"] != grounded.digest(out / "protocol.json")):
        raise RuntimeError("Incomplete or changed generation evidence")
    blind, trace = [], {}
    for index, (raw_row, row) in enumerate(zip(raw, p["samples"]), 1):
        q = cases[row["source_id"]]
        item = f"Q{index:02}"
        direct = raw_row["raw_output"]
        routed, compiled = output_for(row["question"], direct)
        answers = {"direct": direct, "hybrid": routed}
        order = sorted(answers, key=lambda key: grounded.hash_text("v9-blind:" + row["sample_key"] + key))
        labels = dict(zip("AB", order))
        blind.append({"item": item, "question": row["question"], "reference": q["reference"],
                      "outputs": {label: answers[arm] for label, arm in labels.items()}})
        trace[item] = {"source_id": q["id"], "kind": q["kind"], "design": q["design"], "compiled": compiled, "labels": labels}
    return p, raw, blind, trace


def anonymize(root):
    _, _, rows, _ = material(root)
    out = root / DIRECTORY
    PILOT.create_json(out / "anonymous_outputs.json", {"raw_sha256": grounded.digest(out / "raw.jsonl"), "samples": rows})


def reviews(out, rows):
    result, hashes = {}, {}
    blind_hash = grounded.digest(out / "anonymous_outputs.json")
    for i in (1, 2):
        name = f"review_batch{i:02}.json"
        batch = grounded.load(out / name)
        keys = [(row["item"], label) for row in rows[(i - 1) * 12:i * 12] for label in "AB"]
        if (batch["anonymous_outputs_sha256"] != blind_hash or batch["method_identity_seen"] is not False
                or batch["source_answers_used"] is not False or [(r["item"], r["label"]) for r in batch["samples"]] != keys):
            raise RuntimeError("Review did not use complete ordered anonymous materials")
        for row in batch["samples"]:
            if row["status"] not in {"pass", "fail", "uncertain"} or not row["reason"].strip() or type(row["source_issue"]) is not bool:
                raise RuntimeError("Invalid blind review")
            result[row["item"], row["label"]] = row
        hashes[name] = grounded.digest(out / name)
    for row in rows:
        a, b = (result[row["item"], label] for label in "AB")
        if row["outputs"]["A"] == row["outputs"]["B"] and a["status"] != b["status"]:
            raise RuntimeError("Exact copies must receive the same score")
        if (a["source_issue"] or b["source_issue"]) and not all(x["source_issue"] and x["status"] == "uncertain" for x in (a, b)):
            raise RuntimeError("Source issues must be rated symmetrically")
    return result, hashes


def summarize(root):
    import student_replication as prior

    p, raw, blind, trace = material(root)
    out = root / DIRECTORY
    saved = grounded.load(out / "anonymous_outputs.json")
    if saved["samples"] != blind or saved["raw_sha256"] != grounded.digest(out / "raw.jsonl"):
        raise RuntimeError("Anonymous material is not the saved evaluation material")
    audited, hashes = reviews(out, blind)
    records = []
    for item, t in trace.items():
        ratings = {arm: audited[item, label] for label, arm in t["labels"].items()}
        records.append({"item": item, **t, "ratings": ratings})
    def paired(rows):
        return prior.comparison((r["item"], r["ratings"]["direct"]["status"], r["ratings"]["hybrid"]["status"]) for r in rows)
    hits = [r for r in records if r["compiled"]]
    negative = [r for r in records if r["design"] == "negative_control"]
    simple = [r for r in records if r["design"] == "simple"]
    summary = {"method": p["challenged_system"], "natural_coverage_screen": p["natural_coverage_screen"],
               "scope": {"authored_synthetic_questions": len(records), "independent_human_gold": False,
                         "reviewer_method_labels_visible": False, "no_weights_updated": True},
               "stats": {arm: dict(Counter(r["ratings"][arm]["status"] for r in records)) for arm in ("direct", "hybrid")},
               "routes": {"compiled": len(hits), "exact_fallback": len(records) - len(hits),
                          "compiled_simple": sum(r["compiled"] for r in simple), "simple": len(simple),
                          "compiled_negative_control": sum(r["compiled"] for r in negative), "negative_control": len(negative),
                          "model_calls_actual_trial": len(raw), "model_calls_for_hybrid_alone_with_lazy_fallback": len(records) - len(hits),
                          "extra_model_calls_over_direct": 0},
               "paired_all": paired(records), "paired_compiled": paired(hits),
               "cases": records, "protocol_sha256": grounded.digest(out / "protocol.json"),
               "raw_sha256": saved["raw_sha256"], "reviews_sha256": hashes,
               "limits": ["Targeted synthetic families, not a sample of general SG or natural problems.",
                          "Label masking is not proof that reviewer could not infer an arm from its style.",
                          "Coverage scan uses string/numeric-template grouping, not a complete semantic deduplication proof.",
                          "Compared mathematical formulations, not underlying checkpoint quality or final answer accuracy."]}
    PILOT.create_json(out / "final_summary.json", summary)
    PILOT.emit(stage="v9_evaluation_complete", stats=summary["stats"], routes=summary["routes"], paired_all=summary["paired_all"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("freeze", "run", "remote-run", "pull", "anonymize", "summarize"))
    phase = parser.parse_args().phase
    {"freeze": freeze, "run": run, "remote-run": remote, "pull": lambda root: remote(root, pull_only=True),
     "anonymize": anonymize, "summarize": summarize}[phase](ROOT)


if __name__ == "__main__":
    main()
