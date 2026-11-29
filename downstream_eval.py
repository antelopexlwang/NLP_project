import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import stat
import threading
import time
import urllib.error
import urllib.request

import modeling_pilot as pilot


ROOT = Path(__file__).resolve().parent
SOLVER_PROMPT = (
    "Solve the mathematical problem described in the provided text. The text may be a scenario "
    "or a four-part mathematical representation; use only the supplied information. "
    "Keep the explanation concise but sufficient to justify the result. Preserve the requested "
    "answer form, units, ordering, and distinction between a value and an optimizer. "
    "Put exactly one final answer in a LaTeX \\boxed{...} at the end. "
    "For an unordered collection use a set, for an ordered collection use a tuple, and for "
    "a function or equation give the complete requested expression. Do not use tools or external sources."
)
MAX_SOLVER_TOKENS = 4096
BUDGET_CNY = Decimal("20.0")
WORKERS = 4


def digest(path):
    return pilot.sha256_bytes(path.read_bytes())


def expected_jobs(root):
    manifest = json.loads((root / "modeling_eval50_selection.json").read_text(encoding="utf-8"))
    questions_path = root / manifest["questions_file"]
    if digest(questions_path) != manifest["questions_sha256"]:
        raise RuntimeError("Frozen scenario inputs changed")
    questions = pilot.load_jsonl(questions_path)
    after_path = root / "modeling_eval50" / "student_after_raw.jsonl"
    after = pilot.load_jsonl(after_path)
    summary = json.loads((root / "modeling_eval50" / "after_summary.json").read_text(encoding="utf-8"))
    if digest(after_path) != summary["raw_outputs_sha256"]:
        raise RuntimeError("Locked student modeling outputs changed")
    by_id = {r["source_id"]: r for r in after}
    if len(questions) != 50 or len(after) != 50 or {r["source_id"] for r in questions} != set(by_id):
        raise RuntimeError("Downstream comparison requires the same 50 original problems")
    jobs = []
    for question in questions:
        source_id = question["source_id"]
        modeled = by_id[source_id]
        if modeled["condition"] != "student_distilled" or modeled["question_sha256"] != pilot.sha256_bytes(question["question"].encode("utf-8")):
            raise RuntimeError("The student output does not match its original problem")
        for condition, content in [("direct_scenario", question["question"]), ("student_then_solver", modeled["raw_output"])]:
            jobs.append({"source_id": source_id, "source_dataset": question["source_dataset"],
                         "condition": condition, "content": content,
                         "input_sha256": pilot.sha256_bytes(content.encode("utf-8"))})
    return manifest, jobs, summary


def configuration(root, manifest, after_summary):
    return {
        "schema_version": 1, "model": "deepseek-v4-pro", "official_version_reference": "DeepSeek-V4-Pro-0813",
        "endpoint": pilot.ENDPOINT, "system_prompt": SOLVER_PROMPT,
        "thinking": {"type": "disabled"}, "temperature": 0, "top_p": 1,
        "max_tokens": MAX_SOLVER_TOKENS, "response_format": {"type": "text"}, "stream": False,
        "budget_cny": str(BUDGET_CNY), "maximum_concurrency": WORKERS, "automatic_retries": 0,
        "selection_sha256": digest(root / "modeling_eval50_selection.json"),
        "questions_sha256": manifest["questions_sha256"], "student_after_raw_sha256": after_summary["raw_outputs_sha256"],
        "final_adapter_result_sha256": digest(root / "student_training" / "training_result.json"),
        "input_policy": "direct:question_only;two_stage:student_raw_modeling_only;never_ori_question_or_answer",
        "price_reference_date": "2026-11-29", "estimated_cost_policy": "peak_price_without_cache_discount_upper_estimate",
        "peak_input_cny_per_million": "9.0", "peak_output_cny_per_million": "27.0",
        "scoring_policy": "isolated_symbolic_equivalence_then_review_extraction_failures_no_API_judge",
    }


def reserve_cost(content):
    input_bound = len((SOLVER_PROMPT + content).encode("utf-8")) + 1024
    return (Decimal(input_bound) * Decimal("9.0") + Decimal(MAX_SOLVER_TOKENS) * Decimal("27.0")) / Decimal("1000000")


def run_comparison(root):
    output = root / "downstream_eval50"
    if not root.is_dir() or output.is_symlink():
        raise RuntimeError("Unexpected downstream parent directory")
    output.mkdir(exist_ok=True)
    with (output / "generation.lock").open("a") as lock:
        pilot.fcntl.flock(lock, pilot.fcntl.LOCK_EX | pilot.fcntl.LOCK_NB)
        run_locked_comparison(root)


def run_locked_comparison(root):
    manifest, jobs, after_summary = expected_jobs(root)
    config = configuration(root, manifest, after_summary)
    output = root / "downstream_eval50"
    if not output.parent.is_dir() or output.is_symlink():
        raise RuntimeError("Unexpected downstream output location")
    output.mkdir(exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8"))["configuration"] != config:
            raise RuntimeError("Existing solver configuration differs; not overwritten")
    else:
        pilot.create_json(config_path, {"created_at_utc": pilot.utc_now(), "configuration": config})
    config_sha256 = digest(config_path)
    raw_path = output / "solver_raw.jsonl"
    events_path = output / "request_events.jsonl"
    rows = pilot.load_jsonl(raw_path) if raw_path.exists() else []
    events = pilot.load_jsonl(events_path) if events_path.exists() else []
    available = {(j["source_id"], j["condition"]): j for j in jobs}
    done = set()
    for row in rows:
        key = (row["source_id"], row["condition"])
        if (key not in available or key in done or row["request_status"] != "success"
                or row["input_sha256"] != available[key]["input_sha256"] or row["configuration_sha256"] != config_sha256):
            raise RuntimeError("Saved solver request failed or changed; no automatic retry")
        done.add(key)
    attempted = [(event["source_id"], event["condition"]) for event in events if event["event"] == "request_started"]
    if len(attempted) != len(set(attempted)) or set(attempted) - done:
        raise RuntimeError("A prior solver attempt is incomplete; no automatic retry")
    pending = [job for job in jobs if (job["source_id"], job["condition"]) not in done]
    total_reserve = sum(reserve_cost(job["content"]) for job in jobs)
    if total_reserve > BUDGET_CNY:
        raise RuntimeError("The conservative solver cost reserve exceeds the fixed budget")
    if pending:
        if stat.S_IMODE(pilot.KEY_PATH.stat().st_mode) != 0o600 or pilot.KEY_PATH.is_symlink():
            raise RuntimeError("Expected a private mode-600 API key file")
        key = pilot.KEY_PATH.read_text(encoding="utf-8").strip()
        if not key.startswith("sk-") or any(c.isspace() for c in key):
            raise RuntimeError("Invalid private API key configuration")
        mutex = threading.Lock()
        started = time.monotonic()

        def request_one(job):
            with mutex:
                pilot.append_jsonl(events_path, {"event": "request_started", "source_id": job["source_id"],
                                               "condition": job["condition"], "created_at_utc": pilot.utc_now()})
            body = {k: config[k] for k in ["model", "thinking", "temperature", "top_p", "max_tokens", "response_format", "stream"]}
            body["messages"] = [{"role": "system", "content": SOLVER_PROMPT},
                                {"role": "user", "content": "Solve the following problem.\n\n" + job["content"]}]
            request = urllib.request.Request(pilot.ENDPOINT, data=json.dumps(body).encode("utf-8"), method="POST",
                                            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            row = {k: job[k] for k in ["source_id", "source_dataset", "condition", "input_sha256"]}
            row.update(configuration_sha256=config_sha256, created_at_utc=pilot.utc_now(),
                       reserved_peak_cost_bound_cny=str(reserve_cost(job["content"])), ai_generated=True)
            beginning = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    payload = json.load(response)
                choice = payload["choices"][0]
                usage = payload["usage"]
                if not isinstance(usage.get("prompt_tokens"), int) or not isinstance(usage.get("completion_tokens"), int):
                    raise ValueError("Missing usage")
                row.update(request_status="success", raw_output=choice["message"].get("content") or "",
                           finish_reason=choice.get("finish_reason"), truncated=choice.get("finish_reason") == "length",
                           response_model=payload.get("model"), api_request_id=payload.get("id"), usage=usage,
                           elapsed_seconds=round(time.monotonic() - beginning, 4),
                           estimated_peak_cost_cny=str(pilot.peak_usage_cost(usage)))
            except Exception as error:
                row.update(request_status="request_error", error_type=type(error).__name__)
                if isinstance(error, urllib.error.HTTPError):
                    row["http_status"] = error.code
                with mutex:
                    pilot.append_jsonl(raw_path, row)
                raise RuntimeError(f"Solver request failed for {job['source_id']} {job['condition']}; no retry") from None
            with mutex:
                pilot.append_jsonl(raw_path, row)
                pilot.append_jsonl(events_path, {"event": "request_finished", "source_id": job["source_id"],
                                               "condition": job["condition"], "created_at_utc": pilot.utc_now()})
                pilot.emit(stage="solver_generated", source_id=job["source_id"], condition=job["condition"],
                           output_tokens=usage["completion_tokens"], truncated=row["truncated"])
            return row

        iterator = iter(pending)
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            active = {executor.submit(request_one, next(iterator)) for _ in range(min(WORKERS, len(pending)))}
            while active:
                finished, active = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    rows.append(future.result())
                    job = next(iterator, None)
                    if job is not None:
                        active.add(executor.submit(request_one, job))
        wall_seconds = round(time.monotonic() - started, 4)
        key = None
    else:
        wall_seconds = None
    if len(rows) != 100 or len({(r["source_id"], r["condition"]) for r in rows}) != 100:
        raise RuntimeError("The paired solver comparison is incomplete")
    summary = {"originals": 50, "requests": 100, "raw_outputs_sha256": digest(raw_path),
               "configuration_sha256": config_sha256, "reserved_peak_cost_bound_cny": str(total_reserve),
               "actual_bill_verified": False, "maximum_concurrency": WORKERS,
               "wall_seconds_this_execution": wall_seconds,
               "conditions": {condition: {"samples": 50, "truncated": sum(r["truncated"] for r in rows if r["condition"] == condition),
                                           "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in rows if r["condition"] == condition),
                                           "completion_tokens": sum(r["usage"]["completion_tokens"] for r in rows if r["condition"] == condition),
                                           "request_seconds_sum": round(sum(r["elapsed_seconds"] for r in rows if r["condition"] == condition), 4),
                                           "estimated_peak_cost_cny": str(sum(Decimal(r["estimated_peak_cost_cny"]) for r in rows if r["condition"] == condition))}
                              for condition in ["direct_scenario", "student_then_solver"]}}
    path = output / "generation_summary.json"
    if not path.exists():
        pilot.create_json(path, summary)
    pilot.emit(stage="solver_comparison_generated", requests=100, budget_cny=str(BUDGET_CNY))


def extract_final_boxed(text):
    matches = list(re.finditer(r"\\boxed\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start:i - 1] if depth == 0 else None


def compare_answers(gold, raw_output):
    from math_verify import parse, verify

    prediction = extract_final_boxed(raw_output)
    if not prediction:
        return {"automatic_correct": None, "method": "missing_or_invalid_final_box", "prediction": prediction}
    normal = lambda s: re.sub(r"\s+", "", s).replace("\\left", "").replace("\\right", "")
    if normal(gold) == normal(prediction):
        return {"automatic_correct": True, "method": "exact_normalized_answer", "prediction": prediction}
    try:
        parsed_gold = parse("\\boxed{" + gold + "}")
        parsed_prediction = parse("\\boxed{" + prediction + "}")
    except Exception:
        return {"automatic_correct": None, "method": "symbolic_parse_failure", "prediction": prediction}
    if (not parsed_gold or not parsed_prediction
            or all(isinstance(value, str) for value in parsed_gold)
            or all(isinstance(value, str) for value in parsed_prediction)):
        return {"automatic_correct": None, "method": "symbolic_parse_failure", "prediction": prediction}
    try:
        correct = bool(verify(parsed_gold, parsed_prediction))
    except Exception:
        return {"automatic_correct": None, "method": "symbolic_verification_failure", "prediction": prediction}
    return {"automatic_correct": correct, "method": "math_verify_0.8.0", "prediction": prediction}


def score_comparison(root):
    output = root / "downstream_eval50"
    with (output / "score.lock").open("a") as lock:
        pilot.fcntl.flock(lock, pilot.fcntl.LOCK_EX | pilot.fcntl.LOCK_NB)
        score_locked_comparison(root)


def score_locked_comparison(root):
    output = root / "downstream_eval50"
    path = output / "automatic_scores.jsonl"
    if path.exists():
        raise RuntimeError("Automatic scores already exist; not overwritten")
    raw = pilot.load_jsonl(output / "solver_raw.jsonl")
    generated = json.loads((output / "generation_summary.json").read_text(encoding="utf-8"))
    if (len(raw) != 100 or any(r["request_status"] != "success" for r in raw)
            or digest(output / "solver_raw.jsonl") != generated["raw_outputs_sha256"]
            or any(r["configuration_sha256"] != generated["configuration_sha256"] for r in raw)
            or len({(r["source_id"], r["condition"]) for r in raw}) != 100
            or any(sum(r["condition"] == c for r in raw) != 50 for c in ["direct_scenario", "student_then_solver"])):
        raise RuntimeError("Generation was not completed or frozen outputs changed")
    manifest = json.loads((root / "modeling_eval50_selection.json").read_text(encoding="utf-8"))
    source = {row["id"]: row for row in pilot.load_jsonl(root / manifest["source_file"])}
    scores = []
    for row in sorted(raw, key=lambda r: (r["source_id"], r["condition"])):
        grade = compare_answers(source[row["source_id"]]["answer"], row["raw_output"])
        score = {"source_id": row["source_id"], "condition": row["condition"],
                 "gold_answer": source[row["source_id"]]["answer"], "truncated": row["truncated"], **grade}
        scores.append(score)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("".join(json.dumps(score, ensure_ascii=False) + "\n" for score in scores))
    pilot.create_json(output / "automatic_score_summary.json", {
        "samples_per_condition": 50,
        "conditions": {c: {"automatic_correct": sum(r["automatic_correct"] is True for r in scores if r["condition"] == c),
                           "automatic_incorrect": sum(r["automatic_correct"] is False for r in scores if r["condition"] == c),
                           "needs_review": sum(r["automatic_correct"] is None for r in scores if r["condition"] == c),
                           "truncated_outputs": sum(r["truncated"] for r in scores if r["condition"] == c)}
                       for c in ["direct_scenario", "student_then_solver"]},
        "scoring_reads_answers_only_after_generation": True, "API_judge_calls": 0,
        "raw_outputs_sha256": digest(output / "solver_raw.jsonl"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["generate", "score"])
    args = parser.parse_args()
    {"generate": lambda: run_comparison(ROOT), "score": lambda: score_comparison(ROOT)}[args.phase]()
