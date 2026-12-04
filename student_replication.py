import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import shlex
import stat

import student_grounded as v7

ROOT = Path(__file__).resolve().parent
DIRECTORY = "student_training_v8"
ARMS = ("direct", "summary")
STAGES = {"direct": ("final",), "summary": ("notes", "final")}
REVIEW_BLOCKS = (("native", 0, 18), ("native", 18, 35), ("aime", 0, 13), ("aime", 13, 26))
SOURCE_REVIEW_TAGS = {"consistent", "ambiguous", "mismatch"}
VERDICTS = {"pass", "fail", "uncertain"}
INPUT_KEYS = {"sample_key", "source_dataset", "source_id", "question", "cohort", "stratum", "original_group_sha256"}
READY_FILES = ("attempt.json", "events.jsonl", "raw.jsonl", "generation_result.json")
SCRIPT = "student_replication.py"
DEPENDENCIES = (SCRIPT,) + v7.DEPENDS
SEED = 20261202
ORIGINALS_PER_SESSION = 15
BOOTSTRAP_DRAWS = 20000
RULE = {"minimum_jointly_decidable": 40, "minimum_jointly_decidable_fraction": 0.8,
        "minimum_native_jointly_decidable": 24, "minimum_aime_jointly_decidable": 16,
        "minimum_net_gain": 0.05, "maximum_exact_mcnemar_p": 0.05,
        "require_positive_bootstrap_lower_bound": True,
        "require_positive_gain_in_both_cohorts": True,
        "require_positive_gain_under_worst_case_review_uncertainty": True,
        "maximum_confirmed_regressions_per_known_direct_pass": 0.10,
        "maximum_total_token_ratio": 2.5, "maximum_generation_seconds_ratio": 2.0}
HISTORICAL_DIRECTORIES = ("pilot_modeling", "modeling_challenge", "modeling_compositional",
                          "modeling_eval50", "downstream_eval50", "modeling_primary/evaluation",
                          "student_training_v2", "student_training_v3", "student_training_v4",
                          "student_training_v5", "student_training_v7")


def output(root):
    out = root / DIRECTORY
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise RuntimeError("Unexpected replication output path")
    return out


def input_digest(root, name, expected):
    if v7.digest(root / name) != expected:
        raise RuntimeError(f"Frozen input changed: {name}")


def original_group(text):
    text = re.sub(r"\\(?:tfrac|dfrac)\b", r"\\frac", text)
    return v7.hash_text(v7.normalize(text))


def project_input(row, cohort, stratum, original):
    return {**{k: row[k] for k in ("sample_key", "source_dataset", "source_id", "question")},
            "cohort": cohort, "stratum": stratum, "original_group_sha256": original_group(original)}


def historical_exposure_check(root, candidates):
    keys = {r["sample_key"] for r in candidates}
    hashes = {v7.hash_text(r["question"]) for r in candidates}
    ids = {(r["source_dataset"], r["source_id"]) for r in candidates}
    scanned = 0
    for directory in HISTORICAL_DIRECTORIES:
        for file in (root / directory).rglob("*.jsonl"):
            if not ("raw" in file.stem or "baseline" in file.stem):
                continue
            for row in v7.pilot.load_jsonl(file):
                identity = row.get("source_dataset"), row.get("source_id")
                if (row.get("sample_key") in keys or row.get("question_sha256") in hashes or identity in ids):
                    raise RuntimeError(f"Previously saved prediction for intended replication question: {file.name}")
                scanned += 1
    return scanned


def prepare(root):
    out = output(root)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError("Replication preparation does not overwrite existing files")
    v7_protocol = v7.read_protocol(root)
    for name, digest in v7_protocol["provenance_sha256"].items():
        input_digest(root, name, digest)
    v7_summary = v7.load(root / "student_training_v7/final_summary.json")
    input_digest(root, "student_training_v7/protocol.json", v7_summary["provenance"]["protocol_sha256"])
    primary = v7.load(root / "modeling_primary/heldout.json")
    primary_protocol = root / "modeling_primary/protocol.json"
    input_digest(root, "modeling_primary/protocol.json", primary["protocol_sha256"])
    old_native = v7.load(primary_protocol)
    old_questions = primary["samples"] + v7_protocol["samples"]
    used = {r["sample_key"] for r in old_questions}
    used_groups = {original_group(r["question"]) for r in old_questions}
    used_groups |= {original_group(r["ori_question"]) for r in v7.pilot.load_jsonl(root / v7.SOURCE_FILE)}
    refs = {"student_training_v7/protocol.json", "student_training_v7/final_summary.json", v7.SOURCE_FILE,
            "modeling_primary/protocol.json", "modeling_primary/candidate_inputs.json", "modeling_primary/heldout.json",
            "student_training_v3/protocol.json", "student_training_v3/evaluation_inputs.json",
            "student_training_v3/holdout_quality_review.json", "student_training_v3/implementation_manifest.json"}
    prior_aime = v7.load(root / "student_training_v3/protocol.json")
    aime_manifest = v7.load(root / "student_training_v3/implementation_manifest.json")
    for key, name in (("protocol_sha256", "protocol.json"), ("inputs_sha256", "evaluation_inputs.json"),
                      ("holdout_quality_sha256", "holdout_quality_review.json")):
        input_digest(root, "student_training_v3/" + name, aime_manifest[key])
    aime_input = v7.load(root / "student_training_v3/evaluation_inputs.json")
    aime_qa = v7.load(root / "student_training_v3/holdout_quality_review.json")
    if (aime_input["source_answer_included"] is not False or aime_qa["student_outputs_used"] is not False
            or aime_qa["final_answers_used"] is not False
            or [r["sample_key"] for r in aime_input["samples"]] != prior_aime["evaluation_keys"]
            or aime_qa["protocol_sha256"] != aime_manifest["protocol_sha256"]):
        raise RuntimeError("The archived AIME cohort is not the locked answer-free input review")
    aide = {r["sample_key"]: r for r in aime_qa["samples"]}
    if len(aide) != 60 or set(aide) != set(prior_aime["evaluation_keys"]):
        raise RuntimeError("AIME input and quality membership differ")
    aimelines = {}
    for name, digest in prior_aime["source_files_sha256"].items():
        input_digest(root, name, digest)
        refs.add(name)
        aimelines[name] = {r["id"]: {k: r[k] for k in ("question", "ori_question")}
                           for r in v7.pilot.load_jsonl(root / name)}
    native = []
    aime = []
    prior_source_issues = []
    for row in aime_input["samples"]:
        key = row["sample_key"]
        review = aide[key]
        year = row["source_dataset"].split("/")[1]
        src = aimelines[row["source_file"]][row["source_id"]]
        if src["question"] != row["question"]:
            raise RuntimeError("AIME source text changed")
        if review["decision"] != "accept":
            prior_source_issues.append({"sample_key": key, "stratum": year, "decision": review["decision"],
                                        "reason": review["reason"], "model_calls_planned": 0})
            continue
        item = project_input(row, "aime", year, src["ori_question"])
        if item["original_group_sha256"] in used_groups or key in used:
            raise RuntimeError("Historically exposed or duplicate accepted AIME original")
        used_groups.add(item["original_group_sha256"])
        aime.append({"input": item, "source_reference": {k: review[k] for k in ("reason", "required", "target")}})
    used_groups |= {original_group(r["ori_question"]) for rows in aimelines.values() for r in rows.values()}
    bank = v7.load(root / "modeling_primary/candidate_inputs.json")
    if bank["source_solution_included"] is not False:
        raise RuntimeError("Native bank is not answer-free")
    candidates = {r["sample_key"]: r for r in bank["samples"]}
    native_bank_hash = v7.digest(root / "modeling_primary/candidate_inputs.json")
    excluded_aliases = {key for group in old_native["numbers_only_alias_groups"] for key in group["excluded_variant_keys"]}
    for file, digest in sorted(primary["quality_review_files_sha256"].items()):
        name = f"modeling_primary/{file}"
        refs.add(name)
        input_digest(root, name, digest)
        report = v7.load(root / name)
        if (report["candidate_inputs_sha256"] != native_bank_hash or report["protocol_sha256"] != primary["protocol_sha256"]
                or report["model_outputs_used"] is not False or report["source_solution_used"] is not False):
            raise RuntimeError("Native source review no longer matches its input-only bank")
        for review in report["samples"]:
            key = review["sample_key"]
            if key in used or key in excluded_aliases or review["decision"] != "accept" or review["task_style"] != "native_story":
                continue
            row = candidates[key]
            if row["question_sha256"] != v7.hash_text(row["question"]):
                raise RuntimeError("Native question digest changed")
            item = project_input(row, "native", row["level"], row["question"])
            if item["original_group_sha256"] in used_groups:
                raise RuntimeError("Historically exposed or duplicate accepted native original")
            used_groups.add(item["original_group_sha256"])
            native.append({"input": item, "source_reference": {k: review[k] for k in ("reason", "required", "target")}})
    for rows in (native, aime):
        rows.sort(key=lambda r: (v7.hash_text("replication-v8:" + r["input"]["sample_key"]), r["input"]["sample_key"]))
    if (len(native), len(aime), len(prior_source_issues)) != (35, 26, 34):
        raise RuntimeError("Frozen source populations do not contain the expected 35+26 candidates and 34 pre-exclusions")
    checked = historical_exposure_check(root, [r["input"] for r in native + aime])
    out.mkdir(exist_ok=True)
    selection = {"schema_version": 1, "rule": RULE, "source_answers_used": False, "model_outputs_used_for_selection": False,
                 "prior_aime_source_issues_not_run": prior_source_issues, "native": native, "aime": aime,
                 "source_reference_must_not_enter_model": True, "historical_output_identity_records_checked": checked,
                 "source_and_dependency_sha256": {n: v7.digest(root / n) for n in sorted(refs | set(DEPENDENCIES))}}
    v7.pilot.create_json(out / "candidates.json", selection)
    v7.pilot.emit(stage="replication_candidates_sealed", candidates=len(native) + len(aime), prior_source_issues=len(prior_source_issues))


def reviewed_sources(out, selection):
    found = {}
    batches = {}
    for number, (cohort, start, stop) in enumerate(REVIEW_BLOCKS, 1):
        name = f"source_review_batch{number:02}.json"
        path = out / name
        batch = v7.load(path)
        expected = [r["input"]["sample_key"] for r in selection[cohort][start:stop]]
        if (batch["candidates_sha256"] != v7.digest(out / "candidates.json") or batch["source_answers_used"] is not False
                or batch["model_outputs_used"] is not False or [r["sample_key"] for r in batch["samples"]] != expected):
            raise RuntimeError("Source review is not complete, ordered and bound to the answer-free candidate list")
        for row in batch["samples"]:
            key = row["sample_key"]
            if key in found or row["status"] not in SOURCE_REVIEW_TAGS or not row["reason"].strip():
                raise RuntimeError("Invalid source review")
            found[key] = {"status": row["status"], "reason": row["reason"]}
        batches[name] = v7.digest(path)
    return found, batches


def seal(root):
    out = output(root)
    selection = v7.load(out / "candidates.json")
    if selection["rule"] != RULE or any((out / n).exists() for n in (*READY_FILES, "protocol.json")):
        raise RuntimeError("Replication design changed or is already sealed")
    for name, digest in selection["source_and_dependency_sha256"].items():
        input_digest(root, name, digest)
    audit, batches = reviewed_sources(out, selection)
    all_rows = [r["input"] for c in ("native", "aime") for r in selection[c]]
    samples = sorted((r for r in all_rows if audit[r["sample_key"]]["status"] == "consistent"),
                     key=lambda r: (v7.hash_text("replication-v8-run:" + r["sample_key"]), r["sample_key"]))
    if len(samples) < RULE["minimum_jointly_decidable"]:
        raise RuntimeError("Too few source-consistent cases for the preregistered replication")
    excluded = [dict(sample_key=r["sample_key"], stratum=r["stratum"], cohort=r["cohort"], **audit[r["sample_key"]])
                for r in all_rows if audit[r["sample_key"]]["status"] != "consistent"]
    protocol = {"schema_version": 1, "frozen_before_model_generation": True, "model": v7.pilot.MODEL_ID,
                "seed": v7.SEED, "settings": v7.SETTINGS, "notes_tokens": v7.NOTES_TOKENS,
                "protocol_origin": "Direct and free-form summary arms reproduce the frozen V7 prompts and greedy caps exactly.",
                "prior_study_comparator_is_same_model_but_not_compute_matched": True,
                "candidate_file_sha256": v7.digest(out / "candidates.json"), "source_review_sha256": batches,
                "dependency_sha256": {n: selection["source_and_dependency_sha256"][n] for n in DEPENDENCIES},
                "source_filter": "Run only pre-output source-confirmed candidates, with every exclusion retained; no backfill.",
                "source_precheck_exclusions": excluded, "prior_aime_source_issues_not_run": selection["prior_aime_source_issues_not_run"],
                "source_answers_included": False, "candidate_predictions_used_for_selection": False, "optimizer_steps": 0,
                "maximum_model_calls": 3 * len(samples), "originals_per_session": ORIGINALS_PER_SESSION,
                "rule": RULE, "statistics_seed": SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
                "rubric": {"pass": "Preserve the necessary objects, domains, constraints, quantities, operation order and objective or demonstrably equivalent target projection.",
                           "fail": "A material changed or missing constraint, state, target or role. An accidentally correct final number is not evidence."
                                   " A format defect is separate unless it obscures the mathematical content.",
                           "uncertain": "Do not force a decision. A new source defect applies symmetrically to both conditions.",
                           "review_scope": "Use only the original and source-only audit. Blind final text only, no assistant notes, method identity or solved answers."},
                "samples": samples}
    v7.pilot.create_json(out / "protocol.json", protocol)
    v7.pilot.emit(stage="replication_protocol_sealed", originals=len(samples), calls=protocol["maximum_model_calls"],
                  source_counts=dict(Counter(r["cohort"] for r in samples)), excluded=len(excluded))


def read_protocol(root):
    out = output(root)
    protocol = v7.load(out / "protocol.json")
    if (protocol["rule"] != RULE or protocol["settings"] != v7.SETTINGS or protocol["notes_tokens"] != v7.NOTES_TOKENS
            or protocol["model"] != v7.pilot.MODEL_ID or protocol["seed"] != v7.SEED
            or protocol["source_answers_included"] is not False or protocol["frozen_before_model_generation"] is not True
            or protocol["statistics_seed"] != SEED or protocol["bootstrap_draws"] != BOOTSTRAP_DRAWS
            or protocol["originals_per_session"] != ORIGINALS_PER_SESSION):
        raise RuntimeError("Changed frozen replication settings")
    rows = protocol["samples"]
    if (not RULE["minimum_jointly_decidable"] <= len(rows) <= 61 or protocol["maximum_model_calls"] != 3 * len(rows)
            or any(set(r) != INPUT_KEYS or r["cohort"] not in {"native", "aime"} for r in rows)
            or any(len({r[k] for r in rows}) != len(rows) for k in ("sample_key", "original_group_sha256"))):
        raise RuntimeError("Frozen model inputs have changed or contain extra fields")
    actual_script = Path(__file__).resolve()
    if v7.digest(actual_script) != protocol["dependency_sha256"][SCRIPT]:
        raise RuntimeError("Replication script differs from its frozen digest")
    for name in v7.DEPENDS:
        input_digest(root, name, protocol["dependency_sha256"][name])
    return protocol


def schedule(rows):
    result = []
    for row in rows:
        key = row["sample_key"]
        for arm in sorted(ARMS, key=lambda a: v7.hash_text("replication-v8-order:" + key + a)):
            result.extend((key, arm, stage) for stage in STAGES[arm])
    return result


def load_jsonl_if_exists(path):
    return v7.pilot.load_jsonl(path) if path.exists() else []


def read_results(out, protocol, complete=False):
    plan = schedule(protocol["samples"])
    raw = load_jsonl_if_exists(out / "raw.jsonl")
    events = load_jsonl_if_exists(out / "events.jsonl")
    if ([v7.event_key(x) for x in raw] != plan[:len(raw)] or [v7.event_key(x) for x in events] != plan[:len(raw)]
            or (complete and len(raw) != len(plan))):
        raise RuntimeError("Incomplete or divergent attempted call; do not resample")
    samples = {r["sample_key"]: r for r in protocol["samples"]}
    saved = {}
    for item, event in zip(raw, events):
        key, arm, stage = v7.event_key(item)
        row = samples[key]
        notes = saved[key, arm, "notes"]["raw_output"] if arm == "summary" and stage == "final" else None
        msg = v7.messages_for(row, arm, stage, notes)
        digest = v7.hash_text(json.dumps(msg, ensure_ascii=False))
        limit = v7.NOTES_TOKENS if stage == "notes" else v7.SETTINGS["max_new_tokens"]
        if (item["messages_sha256"] != digest or event["messages_sha256"] != digest or item["source_id"] != row["source_id"]
                or item["source_dataset"] != row["source_dataset"] or item["question_sha256"] != v7.hash_text(row["question"])
                or item["request_status"] != "success" or item["parameters_updated"] is not False
                or not 0 <= item["completion_tokens"] <= limit or item["prompt_tokens"] + limit > v7.SETTINGS["max_total_tokens"]):
            raise RuntimeError("Saved generation differs from its original input or budget")
        saved[key, arm, stage] = item
    return saved


def run_session(root):
    import fcntl
    import torch

    out = output(root)
    protocol = read_protocol(root)
    with (out / "generation.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "generation_result.json").exists():
            raise RuntimeError("Replication generation already complete")
        saved = read_results(out, protocol)
        witness_path = out / "attempt.json"
        witness = {"protocol_sha256": v7.digest(out / "protocol.json"), "optimizer_steps_planned": 0}
        if witness_path.exists():
            attempt = v7.load(witness_path)
            if any(attempt.get(k) != v for k, v in witness.items()):
                raise RuntimeError("Replication attempt differs from its frozen protocol")
        elif saved:
            raise RuntimeError("Saved outputs have no original attempt")
        else:
            v7.pilot.create_json(witness_path, {**witness, "started_at": v7.pilot.utc_now()})
        plan = schedule(protocol["samples"])
        start = len(saved)
        stop = min(start + 3 * ORIGINALS_PER_SESSION, len(plan))
        rows = {r["sample_key"]: r for r in protocol["samples"]}
        if start < stop:
            torch.manual_seed(v7.SEED)
            model, tokenizer = v7.load_base()
            model.eval()
            model.requires_grad_(False)
            for index, (key, arm, stage) in enumerate(plan[start:stop], start + 1):
                notes = saved[key, arm, "notes"]["raw_output"] if arm == "summary" and stage == "final" else None
                messages = v7.messages_for(rows[key], arm, stage, notes)
                digest = v7.hash_text(json.dumps(messages, ensure_ascii=False))
                event = {"sample_key": key, "condition": arm, "phase": stage, "messages_sha256": digest}
                v7.pilot.append_jsonl(out / "events.jsonl", event)
                cap = v7.NOTES_TOKENS if stage == "notes" else v7.SETTINGS["max_new_tokens"]
                record = v7.generate_record(model, tokenizer, rows[key], messages, {**v7.SETTINGS, "max_new_tokens": cap}, f"v8_{arm}_{stage}")
                record.update(sample_key=key, condition=arm, phase=stage)
                v7.pilot.append_jsonl(out / "raw.jsonl", record)
                saved[key, arm, stage] = record
                v7.pilot.emit(stage="replication_model_call_saved", completed=index, total=len(plan))
        if stop == len(plan):
            read_results(out, protocol, complete=True)
            v7.pilot.create_json(out / "generation_result.json", {"calls": len(plan), "raw_sha256": v7.digest(out / "raw.jsonl"),
                                  "events_sha256": v7.digest(out / "events.jsonl"), "optimizer_steps": 0,
                                  "finished_at": v7.pilot.utc_now()})


def upload_once(sftp, target, data):
    try:
        info = sftp.lstat(str(target))
    except FileNotFoundError:
        with sftp.open(str(target), "wx") as stream:
            stream.write(data)
    else:
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError("Remote transfer target is not a regular file")
    with sftp.open(str(target), "rb") as stream:
        if stream.read() != data:
            raise RuntimeError("Remote transfer contents differ; not overwriting a prior file")


def pull_complete(root, sftp, destination):
    out = output(root)
    for name in READY_FILES:
        with sftp.open(str(destination / name), "rb") as stream:
            data = stream.read()
        local = out / name
        if not local.exists():
            with local.open("xb") as stream:
                stream.write(data)
        elif local.read_bytes() != data:
            raise RuntimeError("Collected files differ; never overwrite a saved result")


def remote_run(root):
    from student_training_v6 import remote_runner as remote

    protocol = read_protocol(root)
    out = output(root)
    input_digest(root, f"{DIRECTORY}/candidates.json", protocol["candidate_file_sha256"])
    for name, digest in protocol["source_review_sha256"].items():
        input_digest(root, f"{DIRECTORY}/{name}", digest)
    destination = remote.REMOTE / DIRECTORY
    for session in range(math.ceil(len(protocol["samples"]) / ORIGINALS_PER_SESSION)):
        with remote.connect() as transport, transport.open_sftp_client() as sftp:
            remote.verify_protected(sftp)
            if not stat.S_ISDIR(sftp.lstat(str(remote.REMOTE)).st_mode):
                raise RuntimeError("Verified project workspace is not a regular directory")
            try:
                info = sftp.lstat(str(destination))
            except FileNotFoundError:
                sftp.mkdir(str(destination))
            else:
                if not stat.S_ISDIR(info.st_mode):
                    raise RuntimeError("Unexpected replication directory type")
            upload_once(sftp, destination / SCRIPT, (root / SCRIPT).read_bytes())
            upload_once(sftp, destination / "protocol.json", (out / "protocol.json").read_bytes())
            if "generation_result.json" not in sftp.listdir(str(destination)):
                workspace = shlex.quote(str(remote.REMOTE))
                command = (f"cd {workspace} && PYTHONPATH={workspace} {shlex.quote(remote.PYTHON)} -B "
                           f"{shlex.quote(str(destination / SCRIPT))} run-session")
                remote.execute(transport, command)
            if "generation_result.json" in sftp.listdir(str(destination)):
                pull_complete(root, sftp, destination)
                remote.verify_protected(sftp)
                return
    raise RuntimeError("Frozen execution budget ended without complete generation")


def blind_payload(root, protocol, raw):
    out = output(root)
    selection = v7.load(out / "candidates.json")
    input_digest(root, f"{DIRECTORY}/candidates.json", protocol["candidate_file_sha256"])
    audits, batches = reviewed_sources(out, selection)
    if batches != protocol["source_review_sha256"]:
        raise RuntimeError("Source review was altered after sealing")
    references = {r["input"]["sample_key"]: r["source_reference"] for c in ("native", "aime") for r in selection[c]}
    anonymized, mapping = [], {}
    for index, row in enumerate(protocol["samples"], 1):
        item, key = f"Q{index:02d}", row["sample_key"]
        order = sorted(ARMS, key=lambda a: v7.hash_text("replication-v8-blind:" + key + a))
        if audits[key]["status"] != "consistent":
            raise RuntimeError("Source-inadequate original reached generation")
        mapping[item] = dict(zip("AB", order))
        anonymized.append({"item": item, "question": row["question"], "source_reference": references[key],
                           "outputs": {label: raw[key, arm, "final"]["raw_output"] for label, arm in mapping[item].items()}})
    return anonymized, mapping


def complete_results(root, protocol):
    out = output(root)
    raw = read_results(out, protocol, complete=True)
    finished = v7.load(out / "generation_result.json")
    attempt = v7.load(out / "attempt.json")
    if (finished["calls"] != len(raw) or finished["optimizer_steps"] != 0
            or finished["raw_sha256"] != v7.digest(out / "raw.jsonl") or finished["events_sha256"] != v7.digest(out / "events.jsonl")
            or attempt["protocol_sha256"] != v7.digest(out / "protocol.json") or attempt["optimizer_steps_planned"] != 0):
        raise RuntimeError("Generation provenance mismatch")
    return raw


def anonymize(root):
    protocol = read_protocol(root)
    raw = complete_results(root, protocol)
    rows, _ = blind_payload(root, protocol, raw)
    out = output(root)
    v7.pilot.create_json(out / "anonymous_outputs.json", {"raw_sha256": v7.digest(out / "raw.jsonl"), "samples": rows})


def comparison(pairs):
    pairs = list(pairs)
    counts = Counter((direct, summary) for _, direct, summary in pairs)
    known = [(item, direct, summary) for item, direct, summary in pairs if "uncertain" not in (direct, summary)]
    repaired = [item for item, d, s in known if (d, s) == ("fail", "pass")]
    regressed = [item for item, d, s in known if (d, s) == ("pass", "fail")]
    discordant = len(repaired) + len(regressed)
    n = len(known)
    values = [int(s == "pass") - int(d == "pass") for _, d, s in known]
    rng = random.Random(SEED)
    interval = None
    if n:
        draws = sorted(sum(rng.choices(values, k=n)) / n for _ in range(BOOTSTRAP_DRAWS))
        interval = [draws[int(p * (len(draws) - 1))] for p in (0.025, 0.975)]
    worst_gain = sum(int(s == "pass") - int(d != "fail") for _, d, s in pairs) / len(pairs) if pairs else None
    best_gain = sum(int(s != "fail") - int(d == "pass") for _, d, s in pairs) / len(pairs) if pairs else None
    return {"originals": len(pairs), "jointly_decidable": n, "uncertain_pairs": len(pairs) - n,
            "transitions": {f"{d}_to_{s}": count for (d, s), count in sorted(counts.items())},
            "repaired": repaired, "regressed": regressed,
            "net_gain_on_jointly_decidable": (len(repaired) - len(regressed)) / n if n else None,
            "direct_passes_among_jointly_decidable": sum(d == "pass" for _, d, _ in known),
            "exact_two_sided_mcnemar_p": min(1.0, 2 * sum(math.comb(discordant, i)
                for i in range(min(len(repaired), len(regressed)) + 1)) / 2**discordant),
            "paired_bootstrap95_on_jointly_decidable": interval, "uncertainty_bounds_on_all_inferred": [worst_gain, best_gain]}


def qualification(overall, strata, costs):
    known = overall["jointly_decidable"]
    coverage = known / overall["originals"]
    passes = overall["direct_passes_among_jointly_decidable"]
    regression_rate = len(overall["regressed"]) / passes if passes else None
    token_ratio = costs["summary"]["total_tokens"] / costs["direct"]["total_tokens"]
    seconds_ratio = costs["summary"]["generation_seconds"] / costs["direct"]["generation_seconds"]
    quality = {
        "enough_decidable": known >= RULE["minimum_jointly_decidable"] and coverage >= RULE["minimum_jointly_decidable_fraction"],
        "native_covers_minimum": strata["native"]["jointly_decidable"] >= RULE["minimum_native_jointly_decidable"],
        "aime_covers_minimum": strata["aime"]["jointly_decidable"] >= RULE["minimum_aime_jointly_decidable"],
        "net_gain_at_least_floor": (overall["net_gain_on_jointly_decidable"] or 0) >= RULE["minimum_net_gain"],
        "exact_p_at_most_ceiling": overall["exact_two_sided_mcnemar_p"] <= RULE["maximum_exact_mcnemar_p"],
        "positive_bootstrap_lower_bound": bool(overall["paired_bootstrap95_on_jointly_decidable"]
            and overall["paired_bootstrap95_on_jointly_decidable"][0] > 0),
        "positive_in_both_cohorts": all((strata[c]["net_gain_on_jointly_decidable"] or 0) > 0 for c in ("native", "aime")),
        "positive_under_worst_case_review_uncertainty": overall["uncertainty_bounds_on_all_inferred"][0] > 0,
    }
    operating = {"token_ratio_at_most_ceiling": token_ratio <= RULE["maximum_total_token_ratio"],
                 "seconds_ratio_at_most_ceiling": seconds_ratio <= RULE["maximum_generation_seconds_ratio"],
                 "confirmed_regression_rate_at_most_ceiling": regression_rate is not None
                 and regression_rate <= RULE["maximum_confirmed_regressions_per_known_direct_pass"]}
    return {"quality_checks": quality, "operating_checks": operating, "observed_jointly_decidable_fraction": coverage,
            "confirmed_regressions_per_known_direct_pass": regression_rate, "token_ratio": token_ratio, "generation_seconds_ratio": seconds_ratio,
            "quality_replication_passed": all(quality.values()), "stable_gain_gate_passed": all(quality.values()) and all(operating.values())}


def reviewed_outputs(out, anon):
    rows = {}
    file_hashes = {}
    blind_hash = v7.digest(out / "anonymous_outputs.json")
    for path in sorted(out.glob("review_batch*.json")):
        review = v7.load(path)
        if (review["anonymous_outputs_sha256"] != blind_hash or review["method_identity_seen"] is not False
                or review["source_answers_used"] is not False):
            raise RuntimeError("Review not bound to answer-free masked outputs")
        for row in review["samples"]:
            key = row["item"], row["label"]
            if (key in rows or row["status"] not in VERDICTS or not row["reason"].strip()
                    or not isinstance(row["error_types"], list) or bool(row["error_types"]) != (row["status"] == "fail")
                    or type(row["source_issue"]) is not bool or type(row["unsolicited_computation"]) is not bool):
                raise RuntimeError("Duplicate or invalid masked review")
            rows[key] = row
        file_hashes[path.name] = v7.digest(path)
    if set(rows) != {(r["item"], label) for r in anon for label in "AB"}:
        raise RuntimeError("Not all final outputs have been assessed")
    for item in anon:
        first, second = (rows[item["item"], label] for label in "AB")
        if (first["source_issue"] or second["source_issue"]) and not all(r["source_issue"] and r["status"] == "uncertain" for r in (first, second)):
            raise RuntimeError("Source defects must be symmetric")
        if item["outputs"]["A"] == item["outputs"]["B"] and any(first[k] != second[k] for k in ("status", "unsolicited_computation")):
            raise RuntimeError("Identical texts must be scored identically")
    return rows, file_hashes


def summarize(root):
    protocol = read_protocol(root)
    raw = complete_results(root, protocol)
    out = output(root)
    anon, mapping = blind_payload(root, protocol, raw)
    if v7.load(out / "anonymous_outputs.json")["samples"] != anon:
        raise RuntimeError("Reviewed record differs from its generated original")
    reviews, hashes = reviewed_outputs(out, anon)
    cases = []
    for blind, row in zip(anon, protocol["samples"]):
        item = blind["item"]
        cases.append({"item": item, "sample_key": row["sample_key"], "source_id": row["source_id"], "cohort": row["cohort"],
                      "stratum": row["stratum"], "review": {arm: reviews[item, label] for label, arm in mapping[item].items()}})
    def pairs(rows):
        return [(r["item"], r["review"]["direct"]["status"], r["review"]["summary"]["status"]) for r in rows]
    overall = comparison(pairs(cases))
    strata = {value: comparison(pairs([r for r in cases if value in (r["cohort"], r["stratum"])]))
              for value in ("native", "aime", "AIME-2024", "AIME-2025", "Level 4", "Level 5")}
    conditions = {}
    costs = {}
    for arm in ARMS:
        calls = [x for x in raw.values() if x["condition"] == arm]
        final = [x for x in calls if x["phase"] == "final"]
        notes = [x for x in calls if x["phase"] == "notes"]
        statuses = Counter(r["review"][arm]["status"] for r in cases)
        conditions[arm] = {"pass": statuses["pass"], "fail": statuses["fail"], "uncertain": statuses["uncertain"],
                           "json_valid": sum(r["schema_valid"] for r in final), "final_truncations": sum(r["truncated"] for r in final),
                           "note_truncations": sum(r["truncated"] for r in notes),
                           "unsolicited_computation": sum(r["review"][arm]["unsolicited_computation"] for r in cases),
                           "error_types": dict(Counter(e for r in cases for e in r["review"][arm]["error_types"]))}
        total = sum(r["prompt_tokens"] + r["completion_tokens"] for r in calls)
        costs[arm] = {"calls": len(calls), "prompt_tokens": sum(r["prompt_tokens"] for r in calls),
                      "completion_tokens": sum(r["completion_tokens"] for r in calls), "total_tokens": total,
                      "generation_seconds": sum(r["elapsed_seconds"] for r in calls)}
    summary = {"schema_version": 1, "overall": overall, "strata": strata, "conditions": conditions, "costs": costs,
               "qualification": qualification(overall, strata, costs), "rule": protocol["rule"], "cases": cases,
               "input_ledger": {"prechecked_as_source_issues": len(protocol["source_precheck_exclusions"]),
                                "prior_aime_source_issues_not_run": len(protocol["prior_aime_source_issues_not_run"]),
                                "inferred_originals": len(cases), "no_backfill": True},
               "protocol_sha256": v7.digest(out / "protocol.json"), "review_batch_sha256": hashes,
               "raw_sha256": v7.digest(out / "raw.jsonl"), "optimizer_steps": 0, "paid_model_api_calls": 0,
               "independent_human_gold": False,
               "limits": ["Public pretraining exposure unknown; frozen purpose-specific source cohorts.",
                          "Same model/greedy decoder/final token cap; summary has an additional call.",
                          "Paired interval describes this data design, not performance on all mathematical modeling tasks.",
                          "No new downstream solving accuracy inference."]}
    v7.pilot.create_json(out / "final_summary.json", summary)
    v7.pilot.emit(stage="replication_summarized", **{k: summary[k] for k in ("overall", "conditions", "costs", "qualification")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "seal", "run-session", "remote-run", "anonymize", "summarize"))
    phase = parser.parse_args().phase
    root = ROOT.parent if ROOT.name == DIRECTORY else ROOT
    {"prepare": prepare, "seal": seal, "run-session": run_session, "remote-run": remote_run,
     "anonymize": anonymize, "summarize": summarize}[phase](root)


if __name__ == "__main__":
    main()
