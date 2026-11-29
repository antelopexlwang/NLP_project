import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import stat
import sys

import paramiko


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import student_train as training

HOST = "36.103.234.30"
USERNAME = "ubuntu"
KEY_FILE = Path("C:/Users/wxl/.ssh/id_ed25519")
ORIGINAL = PurePosixPath("/home/ubuntu/nlp-data/project")
DEPLOYMENT = ORIGINAL / "student_training_v2"
WORKSPACE = DEPLOYMENT / "workspace"
PYTHON = "/home/ubuntu/nlp-data/envs/student/bin/python"
EXTRA_FILES = (
    "test_modeling_pilot.py", "test_downstream_eval.py", "downstream_eval.py",
    "modeling_challenge_rules.json", "modeling_compositional_rules.json",
    "modeling_compositional_variants.jsonl", "day1_train_structured.jsonl",
    "modeling_eval50_questions.jsonl",
)


def connect():
    client = paramiko.SSHClient()
    client.load_host_keys(str(ROOT / "student_training_v2" / "ssh_known_hosts"))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(HOST, port=22, username=USERNAME, key_filename=str(KEY_FILE),
                   allow_agent=False, look_for_keys=False, timeout=15, auth_timeout=15)
    client.get_transport().set_keepalive(30)
    return client


def execute(client, command, payload=None, capture=False, read_timeout=120):
    stdin, stdout, stderr = client.exec_command(command, timeout=120)
    stdout.channel.set_combine_stderr(True)
    stdout.channel.settimeout(read_timeout)
    if payload is not None:
        stdin.write(payload)
    stdin.channel.shutdown_write()
    lines = []
    for line in stdout:
        if capture:
            lines.append(line)
        else:
            print(line, end="", flush=True)
    status = stdout.channel.recv_exit_status()
    if status:
        raise RuntimeError(f"Remote command stopped with exit status {status}; preserve its records")
    return "".join(lines)


def python(client, source, payload=None, capture=False):
    return execute(client, PYTHON + " -B -c " + shlex.quote(source), payload, capture)


def intended_files(protocol):
    names = set(protocol["legacy_artifact_sha256"]) | set(training.BASE_KL_IMPLEMENTATION_FILES)
    names.update(EXTRA_FILES)
    names.add(protocol["source_file"])
    names.update("student_training_v2/" + name for name in (
        "protocol.json", "holdout_quality_review.json", "heldout.json", "implementation_manifest.json"))
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not (ROOT / name).is_file():
            raise RuntimeError("Unexpected deployment input path")
    return sorted(names)


def make_directory(sftp, path):
    path = PurePosixPath(path)
    try:
        info = sftp.lstat(str(path))
    except FileNotFoundError:
        if not stat.S_ISDIR(sftp.stat(str(path.parent)).st_mode):
            raise RuntimeError("Deployment parent is not a directory")
        sftp.mkdir(str(path))
        info = sftp.lstat(str(path))
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise RuntimeError("Unexpected deployment directory type")


def deploy(client):
    protocol, _, _ = training.check_base_kl_experiment(ROOT)
    training.check_base_kl_implementation(ROOT)
    names = intended_files(protocol)
    hashes = {name: training.data_hash(ROOT / name) for name in names}
    source = '''import hashlib,json,sys
from pathlib import Path
original=Path('/home/ubuntu/nlp-data/project')
payload=json.load(sys.stdin)
expected=payload['legacy']
baseline={}
for name,digest in expected.items():
    path=original/name
    if not path.is_file():
        if name=='modeling_eval50/anonymous_model_outputs.jsonl': continue
        raise RuntimeError('Missing historical artifact: '+name)
    raw=path.read_bytes()
    actual=hashlib.sha256(raw).hexdigest()
    baseline[name]=actual
    if actual!=digest:
        if name!='student_training/data_manifest.json': raise RuntimeError('Historical artifact mismatch: '+name)
        if hashlib.sha256(raw.replace(b'\\r\\n',b'\\n')).hexdigest()!=payload['normalized_manifest_sha256']:
            raise RuntimeError('Historical manifest differs beyond line endings')
print(json.dumps(baseline))
'''
    manifest_bytes = (ROOT / "student_training" / "data_manifest.json").read_bytes()
    payload = {"legacy": protocol["legacy_artifact_sha256"],
               "normalized_manifest_sha256": hashlib.sha256(manifest_bytes.replace(b"\r\n", b"\n")).hexdigest()}
    baseline = json.loads(python(client, source, json.dumps(payload), capture=True))
    sftp = client.open_sftp()
    make_directory(sftp, DEPLOYMENT)
    make_directory(sftp, WORKSPACE)
    for name in names:
        directory = WORKSPACE
        for component in PurePosixPath(name).parent.parts:
            directory /= component
            make_directory(sftp, directory)
    binaries = [name for name in names if name.endswith(".safetensors")]
    source = '''import hashlib,json,shutil,sys
from pathlib import Path
original=Path('/home/ubuntu/nlp-data/project')
work=original/'student_training_v2/workspace'
for name,digest in json.load(sys.stdin).items():
    src=original/name
    dst=work/name
    assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
    if dst.exists():
        assert hashlib.sha256(dst.read_bytes()).hexdigest()==digest
    else:
        assert dst.parent.is_dir()
        with src.open('rb') as incoming,dst.open('xb') as outgoing:
            shutil.copyfileobj(incoming,outgoing)
print('Matching historical adapter copied without changing its original')
'''
    python(client, source, json.dumps({name: hashes[name] for name in binaries}))
    uploaded = 0
    reused = 0
    for name in names:
        if name in binaries:
            continue
        destination = str(WORKSPACE / name)
        try:
            with sftp.open(destination, "rb") as existing:
                digest = hashlib.sha256(existing.read()).hexdigest()
            if digest != hashes[name]:
                raise RuntimeError("Existing isolated artifact differs; do not overwrite: " + name)
            reused += 1
        except FileNotFoundError:
            with sftp.open(destination, "wx") as outgoing:
                outgoing.write((ROOT / name).read_bytes())
            uploaded += 1
    deployment = {"original_project": str(ORIGINAL), "workspace": str(WORKSPACE),
                  "original_artifact_sha256": baseline,
                  "original_missing_files": sorted(set(protocol["legacy_artifact_sha256"]) - set(baseline)),
                  "deployed_files_sha256": hashes, "old_files_overwritten": False,
                  "frozen_protocol_sha256": training.data_hash(ROOT / "student_training_v2/protocol.json")}
    destination = str(DEPLOYMENT / "deployment_manifest.json")
    try:
        with sftp.open(destination, "rb") as existing:
            if json.loads(existing.read()) != deployment:
                raise RuntimeError("The isolated deployment manifest differs")
    except FileNotFoundError:
        with sftp.open(destination, "wx") as outgoing:
            outgoing.write((json.dumps(deployment, indent=2) + "\n").encode("utf-8"))
    source = '''import hashlib,json
from pathlib import Path
parent=Path('/home/ubuntu/nlp-data/project/student_training_v2')
m=json.loads((parent/'deployment_manifest.json').read_text())
work=Path(m['workspace'])
for name,digest in m['deployed_files_sha256'].items():
    assert hashlib.sha256((work/name).read_bytes()).hexdigest()==digest,name
original=Path(m['original_project'])
for name,digest in m['original_artifact_sha256'].items():
    assert hashlib.sha256((original/name).read_bytes()).hexdigest()==digest,name
print(json.dumps({'deployment_verified':True,'files':len(m['deployed_files_sha256']),'old_files_overwritten':False}))
'''
    python(client, source)
    print(json.dumps({"uploaded": uploaded, "byte_identical_reused": reused, "workspace": str(WORKSPACE)}))


def check(client):
    execute(client, PYTHON + " -B " + str(WORKSPACE / "student_train.py") + " v2-check")


def test(client):
    source = '''import subprocess
from pathlib import Path
work=Path('/home/ubuntu/nlp-data/project/student_training_v2/workspace')
assert work.is_dir()
subprocess.run(['/home/ubuntu/nlp-data/envs/student/bin/python','-B','-m','unittest',
                'test_student_train','test_modeling_pilot','test_downstream_eval','-q'],cwd=work,check=True)
'''
    python(client, source)


def smoke(client):
    source = '''import hashlib,json,math,sys,time
from pathlib import Path
root=Path('/home/ubuntu/nlp-data/project/student_training_v2/workspace')
sys.path.insert(0,str(root))
import student_train as t
p,rows=t.check_base_kl_protocol(root)
t.check_base_kl_holdout(root,p)
t.check_base_kl_implementation(root)
out=root/'student_training_v2/gpu_smoke.json'
assert not out.exists(),'GPU smoke result already exists; do not repeat automatically'
import torch
from peft import LoraConfig,get_peft_model
from transformers import set_seed
set_seed(p['training']['seed'])
base,tokenizer=t.load_base()
processed,lengths=t.tokenized_training_rows(tokenizer,rows,p['training']['max_length'])
index=max(range(len(lengths)),key=lambda i:lengths[i])
item=processed[index]
full=tokenizer(item['prompt']+item['completion'],add_special_tokens=False)['input_ids']
prefix=tokenizer(item['prompt'],add_special_tokens=False)['input_ids']
ids=torch.tensor([full],device='cuda')
labels=ids.clone();labels[:,:len(prefix)]=-100
inputs={'input_ids':ids,'attention_mask':torch.ones_like(ids),'labels':labels,'use_cache':False}
model=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',**p['training']['lora']))
model.config.use_cache=False
model.enable_input_require_grads()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
model.train()
before=t.adapter_fingerprint(model)
def ce(model,inputs,return_outputs=False,num_items_in_batch=None):
    outputs=model(**inputs)
    return (outputs.loss,outputs) if return_outputs else outputs.loss
torch.cuda.reset_peak_memory_stats();started=time.monotonic()
loss,outputs,components=t.base_anchored_loss(model,inputs,ce,p['kl']['weight'],chunk_tokens=p['kl']['chunk_tokens'])
loss.backward();torch.cuda.synchronize()
assert t.adapter_fingerprint(model)==before,'Smoke must not update weights'
assert not any(v.grad is not None for n,v in model.named_parameters() if 'lora_' not in n)
grads=[v.grad for v in model.parameters() if v.requires_grad and v.grad is not None]
assert grads and all(torch.isfinite(g).all() for g in grads)
result={'passed':True,'source_id':rows[index]['source_id'],'sequence_tokens':len(full),
        'completion_tokens':len(full)-len(prefix),'optimizer_steps':0,'weights_updated':False,
        'finite_adapter_gradients':True,'base_gradients_absent':True,'loss_components':components,
        'peak_allocated_gib':round(torch.cuda.max_memory_allocated()/1024**3,4),
        'elapsed_seconds':round(time.monotonic()-started,3),'gpu':torch.cuda.get_device_name(0),
        'protocol_sha256':t.data_hash(root/'student_training_v2/protocol.json'),
        'implementation_manifest_sha256':t.data_hash(root/'student_training_v2/implementation_manifest.json')}
t.create_base_kl_json(out,result)
print(json.dumps(result))
'''
    python(client, source)


def verify_originals(client):
    source = '''import hashlib,json
from pathlib import Path
parent=Path('/home/ubuntu/nlp-data/project/student_training_v2')
m=json.loads((parent/'deployment_manifest.json').read_text())
r=Path(m['original_project'])
for name,digest in m['original_artifact_sha256'].items():
    assert hashlib.sha256((r/name).read_bytes()).hexdigest()==digest,name
print(json.dumps({'original_historical_files_unchanged':True,'files':len(m['original_artifact_sha256'])}))
'''
    python(client, source)


def pull(client):
    sftp = client.open_sftp()
    remote = WORKSPACE / "student_training_v2"
    local = ROOT / "student_training_v2"
    downloaded = 0

    def visit(remote_directory, local_directory):
        nonlocal downloaded
        if not local_directory.parent.is_dir() or local_directory.is_symlink():
            raise RuntimeError("Unexpected local result parent")
        local_directory.mkdir(exist_ok=True)
        for info in sftp.listdir_attr(str(remote_directory)):
            if info.filename in {".", ".."} or "/" in info.filename or "\\" in info.filename:
                raise RuntimeError("Unexpected remote result name")
            if stat.S_ISLNK(info.st_mode):
                raise RuntimeError("Result transfer does not follow symbolic links")
            src = remote_directory / info.filename
            dst = local_directory / info.filename
            if stat.S_ISDIR(info.st_mode):
                visit(src, dst)
            elif stat.S_ISREG(info.st_mode):
                with sftp.open(str(src), "rb") as incoming:
                    data = incoming.read()
                if dst.exists():
                    if dst.read_bytes() != data:
                        raise RuntimeError("Existing local result differs; never overwrite: " + str(dst))
                else:
                    with dst.open("xb") as outgoing:
                        outgoing.write(data)
                    downloaded += 1
    visit(remote, local)
    destination = local / "deployment_manifest.json"
    with sftp.open(str(DEPLOYMENT / "deployment_manifest.json"), "rb") as incoming:
        data = incoming.read()
    if destination.exists():
        if destination.read_bytes() != data:
            raise RuntimeError("Local deployment manifest differs")
    else:
        with destination.open("xb") as outgoing:
            outgoing.write(data)
    verify_originals(client)
    print(json.dumps({"new_result_files_downloaded": downloaded, "old_local_results_overwritten": False}))


def blind_rows(raw_by_condition, original_ids):
    conditions = ("base", "saved_sft", "base_kl")
    if set(raw_by_condition) != set(conditions):
        raise RuntimeError("All three predeclared conditions are required")
    by_id = {}
    for condition, rows in raw_by_condition.items():
        by_id[condition] = {row["source_id"]: row for row in rows}
        if len(by_id[condition]) != len(rows) or set(by_id[condition]) != set(original_ids):
            raise RuntimeError("Anonymous review requires complete, nonduplicate original coverage")
    anonymous = []
    key = []
    for source_id in original_ids:
        order = sorted(conditions, key=lambda condition: hashlib.sha256(
            f"sg-base-kl-v2-blind-review:{source_id}:{condition}".encode()).hexdigest())
        for label, condition in zip(("A", "B", "C"), order):
            row = by_id[condition][source_id]
            if row["request_status"] != "success":
                raise RuntimeError("Failed generation cannot silently enter review")
            anonymous.append({"source_id": source_id, "model_label": label,
                              "raw_output": row["raw_output"], "finish_reason": row["finish_reason"],
                              "schema_valid": row["schema_valid"], "truncated": row["truncated"],
                              "completion_tokens": row["completion_tokens"]})
            key.append({"source_id": source_id, "model_label": label, "condition": condition})
    return anonymous, key


def anonymize():
    protocol, _, heldout = training.check_base_kl_experiment(ROOT)
    training.check_base_kl_result(ROOT, protocol)
    folder = ROOT / "student_training_v2" / "modeling_eval80"
    raw = {condition: training.pilot.load_jsonl(folder / f"{condition}_raw.jsonl")
           for condition in protocol["conditions"]}
    ids = [row["source_id"] for row in heldout["samples"]]
    anonymous, key = blind_rows(raw, ids)
    training.write_once_jsonl(folder / "anonymous_model_outputs.jsonl", anonymous)
    training.write_once_json(folder / "review_blinding_key.json", {"mapping": key})
    print(json.dumps({"anonymous_outputs": len(anonymous), "original_questions": len(ids),
                      "training_parameters_changed": False}))


def paired_statistics(before, after, original_ids):
    import math
    import numpy as np

    known = [i for i in original_ids if before[i] in {"pass", "fail"} and after[i] in {"pass", "fail"}]
    fixed = [i for i in known if before[i] == "fail" and after[i] == "pass"]
    regressed = [i for i in known if before[i] == "pass" and after[i] == "fail"]
    different = len(fixed) + len(regressed)
    p_value = min(1.0, 2 * sum(math.comb(different, j) for j in range(min(len(fixed), len(regressed)) + 1))
                  / 2 ** different) if different else 1.0
    differences = np.array([int(after[i] == "pass") - int(before[i] == "pass") for i in known], dtype=np.int8)
    interval = None
    if len(differences):
        rng = np.random.default_rng(20261129)
        indices = rng.integers(0, len(differences), size=(20000, len(differences)))
        samples = differences[indices].mean(axis=1) * 100
        interval = [round(float(value), 3) for value in np.percentile(samples, [2.5, 97.5])]
    return {"known_pairs": len(known), "uncertain_pairs_excluded_from_test": len(original_ids) - len(known),
            "fixed_ids": fixed, "regressed_ids": regressed, "net_pass_change_on_known_pairs": len(fixed) - len(regressed),
            "both_pass": sum(before[i] == after[i] == "pass" for i in known),
            "both_fail": sum(before[i] == after[i] == "fail" for i in known),
            "exact_mcnemar_p_exploratory": p_value,
            "paired_bootstrap_95_percent_interval_pp": interval, "bootstrap_original_unit": True,
            "bootstrap_repetitions": 20000, "bootstrap_seed": 20261129}


def summarize_reviews():
    from collections import Counter
    import statistics

    protocol, _, heldout = training.check_base_kl_experiment(ROOT)
    folder = ROOT / "student_training_v2" / "modeling_eval80"
    ids = [row["source_id"] for row in heldout["samples"]]
    mapping = json.loads((folder / "review_blinding_key.json").read_text(encoding="utf-8"))["mapping"]
    raw = {condition: training.pilot.load_jsonl(folder / f"{condition}_raw.jsonl")
           for condition in protocol["conditions"]}
    expected_anonymous, expected_mapping = blind_rows(raw, ids)
    if (mapping != expected_mapping
            or training.pilot.load_jsonl(folder / "anonymous_model_outputs.jsonl") != expected_anonymous):
        raise RuntimeError("The anonymous outputs or condition mapping changed")
    anonymous_hash = training.data_hash(folder / "anonymous_model_outputs.jsonl")
    review_hash = training.data_hash(ROOT / "student_training_v2/semantic_review_protocol.json")
    reference = json.loads((ROOT / "student_training_v2/review_reference.json").read_text(encoding="utf-8"))
    key = {(row["source_id"], row["model_label"]): row["condition"] for row in mapping}
    reviews = []
    for path in sorted(folder.glob("semantic_review_batch*.json")):
        batch = json.loads(path.read_text(encoding="utf-8"))
        if batch.get("final_answers_used") is not False or batch.get("condition_identity_disclosed") is not False:
            raise RuntimeError("A review batch does not satisfy the fixed blind review procedure")
        if batch.get("anonymous_outputs_sha256") != anonymous_hash or batch.get("review_protocol_sha256") != review_hash:
            raise RuntimeError("A review batch does not match the frozen outputs and semantic rubric")
        reviews.extend(batch["samples"])
    pairs = [(row["source_id"], row["model_label"]) for row in reviews]
    if len(pairs) != len(set(pairs)) or set(pairs) != set(key):
        raise RuntimeError("Every anonymous output must receive exactly one saved review")
    if any(row["semantic_status"] not in {"pass", "fail", "uncertain"} or not row.get("note") for row in reviews):
        raise RuntimeError("Incomplete semantic review")
    statuses = {condition: {} for condition in protocol["conditions"]}
    for row in reviews:
        statuses[key[row["source_id"], row["model_label"]]][row["source_id"]] = row["semantic_status"]
    source_issues = reference["confirmed_input_quality_issue_ids"]
    if any(statuses[condition][source_id] != "uncertain" for condition in protocol["conditions"] for source_id in source_issues):
        raise RuntimeError("Confirmed source-input issues must be treated symmetrically as uncertain")
    conditions = {}
    for condition in protocol["conditions"]:
        rows = training.pilot.load_jsonl(folder / f"{condition}_raw.jsonl")
        counts = Counter(statuses[condition].values())
        tokens = [row["completion_tokens"] for row in rows]
        conditions[condition] = {"samples": len(ids), "semantic_pass": counts["pass"],
                                 "semantic_fail": counts["fail"], "semantic_uncertain": counts["uncertain"],
                                 "pass_percent": 100 * counts["pass"] / len(ids),
                                 "strict_schema_valid": sum(row["schema_valid"] for row in rows),
                                 "truncated": sum(row["truncated"] for row in rows),
                                 "completion_tokens": sum(tokens), "median_completion_tokens": statistics.median(tokens),
                                 "generation_seconds": round(sum(row["elapsed_seconds"] for row in rows), 4),
                                 "raw_outputs_sha256": training.data_hash(folder / f"{condition}_raw.jsonl")}
    comparisons = {}
    for before, after in [("base", "saved_sft"), ("base", "base_kl"), ("saved_sft", "base_kl")]:
        comparisons[after + "_minus_" + before] = paired_statistics(statuses[before], statuses[after], ids)
    adjustment = 0.0
    ordered = sorted(comparisons, key=lambda name: comparisons[name]["exact_mcnemar_p_exploratory"])
    for rank, name in enumerate(ordered):
        adjustment = max(adjustment, min(1.0, (len(ordered) - rank) * comparisons[name]["exact_mcnemar_p_exploratory"]))
        comparisons[name]["holm_adjusted_p_exploratory"] = adjustment
    summary = {"schema_version": 1, "original_questions": len(ids), "conditions": conditions,
               "comparisons": comparisons, "seed": 42, "kl_weight": protocol["kl"]["weight"],
               "checkpoint_policy": protocol["checkpoint_policy"], "independent_human_gold": False,
               "review_protocol_sha256": review_hash, "anonymous_outputs_sha256": anonymous_hash,
               "review_reference_sha256": training.data_hash(ROOT / "student_training_v2/review_reference.json"),
               "confirmed_input_quality_issue_ids": source_issues,
               "scoring": "Anonymous assistant semantic review with lead evidence check, no source answer field.",
               "uncertainty_policy": "Show uncertain separately; paired tests use only pairs where both statuses are known.",
               "limitations": ["Single seed", "Public-data pretraining exposure unknown", "Quality-filtered SG coverage",
                               "Assistant review, not independent human gold", "Paired inference is exploratory"],
               "new_test_used_for_training_or_selection": False}
    training.write_once_json(folder / "semantic_review.json", {"samples": reviews,
                             "review_protocol_sha256": summary["review_protocol_sha256"], "independent_human_gold": False})
    training.write_once_json(folder / "final_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def wait_existing_kl(client, pid):
    source = '''import ctypes,json,os,select,struct,sys,time
from pathlib import Path
root=Path('/home/ubuntu/nlp-data/project/student_training_v2/workspace')
folder=root/'student_training_v2/modeling_eval80'
summary=folder/'base_kl_summary.json'
pid=int(json.load(sys.stdin)['pid'])
libc=ctypes.CDLL(None,use_errno=True)
fd=libc.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK)
if fd<0: raise OSError(ctypes.get_errno(),'inotify_init1 failed')
wd=libc.inotify_add_watch(fd,str(folder).encode(),0x8|0x80|0x100)
if wd<0: raise OSError(ctypes.get_errno(),'inotify_add_watch failed')
try:
    if not summary.exists():
        args=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(bytes([0]))
        expected=str(root/'student_train.py').encode()
        if expected not in args or b'v2-eval' not in args or b'base_kl' not in args:
            raise RuntimeError('Existing PID is not the fixed KL evaluation')
        print(json.dumps({'waiting_for_existing_evaluation':True,'pid':pid,'new_generation_started':False}),flush=True)
        deadline=time.monotonic()+3600
        while True:
            timeout=deadline-time.monotonic()
            if timeout<=0: raise TimeoutError('Existing evaluation did not finish within the monitoring bound; preserve partial outputs')
            ready,_,_=select.select([fd],[],[],timeout)
            if not ready: raise TimeoutError('Existing evaluation monitoring timed out')
            data=os.read(fd,65536)
            offset=0
            closed=False
            while offset+16<=len(data):
                watch,mask,cookie,size=struct.unpack_from('iIII',data,offset)
                name=data[offset+16:offset+16+size].split(bytes([0]))[0].decode()
                offset+=16+size
                if name==summary.name and mask&0x8:
                    closed=True
            if closed:
                break
    sys.path.insert(0,str(root))
    import student_train as t
    p,_,h=t.check_base_kl_experiment(root)
    assert set(t.check_saved_base_kl_evaluations(root,p,h))==set(p['conditions'])
    print(json.dumps({'existing_evaluation_completed':True,'all_three_conditions_saved':True,'new_generation_started':False}),flush=True)
finally:
    os.close(fd)
'''
    execute(client, PYTHON + " -B -c " + shlex.quote(source), json.dumps({"pid": pid}), read_timeout=None)
    verify_originals(client)
    pull(client)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["deploy", "check", "test", "smoke", "train", "eval-base",
                                          "eval-saved-sft", "eval-base-kl", "pull", "verify-originals",
                                          "anonymize", "summarize", "wait-existing-kl"])
    parser.add_argument("--pid", type=int)
    args = parser.parse_args()
    if (args.phase == "wait-existing-kl") != (args.pid is not None):
        parser.error("--pid is required only for wait-existing-kl")
    if args.phase in {"anonymize", "summarize"}:
        {"anonymize": anonymize, "summarize": summarize_reviews}[args.phase]()
        return
    client = connect()
    try:
        actions = {"deploy": deploy, "check": check, "test": test, "smoke": smoke,
                   "pull": pull, "verify-originals": verify_originals}
        if args.phase in actions:
            actions[args.phase](client)
        elif args.phase == "wait-existing-kl":
            wait_existing_kl(client, args.pid)
        else:
            suffix = {"train": "v2-train", "eval-base": "v2-eval --condition base",
                      "eval-saved-sft": "v2-eval --condition saved_sft",
                      "eval-base-kl": "v2-eval --condition base_kl"}[args.phase]
            execute(client, PYTHON + " -B " + str(WORKSPACE / "student_train.py") + " " + suffix,
                    read_timeout=None)
            verify_originals(client)
    finally:
        client.close()


if __name__ == "__main__":
    main()
