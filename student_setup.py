import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request


DATA_ROOT = Path("/home/ubuntu/nlp-data")
PROJECT_ROOT = DATA_ROOT / "project"
ENV_ROOT = DATA_ROOT / "envs" / "student"
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_ROOT = DATA_ROOT / "models" / "Qwen3-4B-Instruct-2507"
SETUP_ROOT = PROJECT_ROOT / ".student-setup"
HF_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MS_REVISION = "2de2439ea21be1dc5cb21f22f88af07e43393cbb"
ARTIFACTS = {
    "LICENSE": (11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
    "config.json": (727, "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba"),
    "generation_config.json": (238, "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48"),
    "merges.txt": (1671839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
    "model.safetensors.index.json": (32819, "d6c42883a895dfef5b0080ed2116a1bcd764f558406b98923d675978a1abf29c"),
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "tokenizer_config.json": (9377, "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3"),
    "vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    "model-00001-of-00003.safetensors": (3957900840, "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6"),
    "model-00002-of-00003.safetensors": (3987450520, "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1"),
    "model-00003-of-00003.safetensors": (99630640, "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d"),
}
EXPECTED_PACKAGES = {
    "torch": "2.6.0",
    "transformers": "4.56.1",
    "peft": "0.17.0",
    "trl": "0.23.1",
    "accelerate": "1.10.1",
    "datasets": "3.6.0",
    "pyarrow": "20.0.0",
    "pandas": "2.2.3",
    "huggingface-hub": "0.34.4",
    "tokenizers": "0.22.0",
    "safetensors": "0.6.2",
    "numpy": "1.26.4",
    "math-verify": "0.8.0",
}


def emit(stage, **values):
    print(json.dumps({"stage": stage, **values}, ensure_ascii=False), flush=True)


def prepare_paths():
    if sys.platform != "linux":
        raise RuntimeError("Run setup on the authorized Linux GPU instance.")
    mount = subprocess.check_output(
        ["findmnt", "-n", "-o", "SOURCE,TARGET,FSTYPE", "--target", str(DATA_ROOT)],
        text=True,
    ).split()
    if mount != ["/dev/vdb", str(DATA_ROOT), "ext4"]:
        raise RuntimeError("The expected training data disk is not mounted.")
    if not PROJECT_ROOT.is_dir():
        raise RuntimeError("The uploaded project directory is missing.")
    for path in [DATA_ROOT / "envs", MODEL_ROOT, SETUP_ROOT,
                 DATA_ROOT / "cache" / "pip", DATA_ROOT / "cache" / "huggingface",
                 DATA_ROOT / "tmp"]:
        if path.exists() and (path.is_symlink() or not path.is_dir()):
            raise RuntimeError(f"Unexpected path type: {path}")
        path.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "TMPDIR": str(DATA_ROOT / "tmp"),
        "PIP_CACHE_DIR": str(DATA_ROOT / "cache" / "pip"),
        "HF_HOME": str(DATA_ROOT / "cache" / "huggingface"),
        "HF_HUB_DISABLE_XET": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONNOUSERSITE": "1",
    })
    os.environ.pop("PYTHONPATH", None)


def write_json(path, value):
    if path.exists():
        path.read_bytes()
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def run(command):
    emit("command", executable=str(command[0]), arguments=[str(x) for x in command[1:]])
    subprocess.run([str(x) for x in command], check=True)


def install_environment(index_url="https://pypi.org/simple"):
    prepare_paths()
    if shutil.disk_usage(DATA_ROOT).free < 25 * 1024 ** 3:
        raise RuntimeError("Insufficient free disk space for environment and model.")
    if ENV_ROOT.exists():
        if not (ENV_ROOT / "pyvenv.cfg").is_file():
            raise RuntimeError("Existing environment path is not a Python venv.")
        config = (ENV_ROOT / "pyvenv.cfg").read_text(encoding="utf-8")
        if "include-system-site-packages = false" not in config:
            raise RuntimeError("The existing venv is not isolated.")
    else:
        python = Path("/home/ubuntu/miniforge3/bin/python")
        if not python.is_file():
            raise RuntimeError("The verified Python interpreter is missing.")
        run([python, "-m", "venv", ENV_ROOT])
    python = ENV_ROOT / "bin" / "python"
    requirements = PROJECT_ROOT / "requirements-student.txt"
    index_options = ["--index-url", index_url, "--timeout", "90",
                     "--retries", "2", "--disable-pip-version-check"]
    run([python, "-m", "pip", "install", *index_options, "--dry-run", "--report",
         SETUP_ROOT / "install-plan.json", "-r", requirements])
    run([python, "-m", "pip", "install", *index_options, "-r", requirements])
    run([python, "-m", "pip", "check"])
    frozen = subprocess.check_output([str(python), "-m", "pip", "freeze"], text=True)
    lock = SETUP_ROOT / "requirements-student.lock.txt"
    if lock.exists():
        lock.read_bytes()
    lock.write_text(frozen, encoding="utf-8")
    activation = PROJECT_ROOT / "student_env.sh"
    if activation.exists():
        activation.read_bytes()
    activation.write_text(
        f"source {ENV_ROOT}/bin/activate\n"
        f"export HF_HOME={DATA_ROOT}/cache/huggingface\n"
        f"export PIP_CACHE_DIR={DATA_ROOT}/cache/pip\n"
        f"export TMPDIR={DATA_ROOT}/tmp\n"
        f"export STUDENT_MODEL_PATH={MODEL_ROOT}\n"
        "export HF_HUB_DISABLE_XET=1\n"
        "export TOKENIZERS_PARALLELISM=false\n"
        "export PYTHONNOUSERSITE=1\n"
        "unset PYTHONPATH\n",
        encoding="utf-8",
    )
    emit("environment_installed", environment=str(ENV_ROOT), isolated=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_valid(path, expected):
    size, digest = expected
    return path.is_file() and path.stat().st_size == size and sha256_file(path) == digest


def download_one(name, expected):
    destination = MODEL_ROOT / name
    if destination.exists():
        if not artifact_valid(destination, expected):
            raise RuntimeError(f"Unexpected existing model file: {destination}")
        emit("artifact_already_verified", file=name)
        return
    partial = destination.with_name(destination.name + ".part")
    size = partial.stat().st_size if partial.exists() else 0
    if size > expected[0]:
        raise RuntimeError(f"Oversized partial download: {partial}")
    if size == expected[0]:
        if not artifact_valid(partial, expected):
            raise RuntimeError(f"Partial-file checksum mismatch: {name}")
        os.replace(partial, destination)
        emit("artifact_verified", file=name, bytes=size)
        return
    query = urllib.parse.urlencode({"Revision": MS_REVISION, "FilePath": name})
    url = f"https://modelscope.cn/api/v1/models/{MODEL_ID}/repo?{query}"
    headers = {"User-Agent": "NLP-Student-Setup/1.0"}
    if size:
        headers["Range"] = f"bytes={size}-"
    request = urllib.request.Request(url, headers=headers)
    started = time.monotonic()
    reported = size
    with urllib.request.urlopen(request, timeout=180) as response:
        if size and response.status != 206:
            raise RuntimeError("The source did not honor the resume range; partial file preserved.")
        if size and not response.headers.get("Content-Range", "").startswith(f"bytes {size}-"):
            raise RuntimeError("The source returned an unexpected resume offset; partial file preserved.")
        if not size and response.status != 200:
            raise RuntimeError(f"Unexpected download status: {response.status}")
        with partial.open("ab" if partial.exists() else "xb") as stream:
            for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                stream.write(chunk)
                size += len(chunk)
                if size > expected[0]:
                    raise RuntimeError(f"Source exceeded expected artifact size: {name}")
                if size - reported >= 128 * 1024 * 1024:
                    emit("download_progress", file=name, bytes=size, total_bytes=expected[0],
                         elapsed_seconds=round(time.monotonic() - started, 1))
                    reported = size
            stream.flush()
            os.fsync(stream.fileno())
    if not artifact_valid(partial, expected):
        raise RuntimeError(f"Downloaded artifact checksum or size mismatch: {name}")
    os.replace(partial, destination)
    emit("artifact_verified", file=name, bytes=size)


def download_model():
    prepare_paths()
    query = urllib.parse.urlencode({"Revision": MS_REVISION, "Recursive": "true"})
    url = f"https://modelscope.cn/api/v1/models/{MODEL_ID}/repo/files?{query}"
    with urllib.request.urlopen(url, timeout=30) as response:
        listing = json.load(response)
    if listing.get("Code") != 200:
        raise RuntimeError("The official model file listing was not available.")
    remote = {item["Path"]: item for item in listing["Data"]["Files"]}
    for name, (size, digest) in ARTIFACTS.items():
        item = remote.get(name)
        if not item or item.get("Size") != size or item.get("Sha256") != digest:
            raise RuntimeError(f"The pinned model artifact changed: {name}")
    needed = sum(size for name, (size, _) in ARTIFACTS.items()
                 if not (MODEL_ROOT / name).exists())
    if shutil.disk_usage(DATA_ROOT).free < needed + 2 * 1024 ** 3:
        raise RuntimeError("Insufficient free space for the verified model files.")
    for name, expected in ARTIFACTS.items():
        download_one(name, expected)
    index = json.loads((MODEL_ROOT / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    if shards != {name for name in ARTIFACTS if name.endswith(".safetensors")}:
        raise RuntimeError("The checkpoint index and downloaded shards do not match.")
    write_json(SETUP_ROOT / "model_manifest.json", {
        "model_id": MODEL_ID,
        "source": "Qwen official ModelScope repository",
        "modelscope_revision": MS_REVISION,
        "matching_huggingface_revision": HF_REVISION,
        "model_path": str(MODEL_ROOT),
        "verified_files": [{"name": name, "bytes": size, "sha256": digest}
                           for name, (size, digest) in ARTIFACTS.items()],
        "weight_shards": sorted(shards),
    })
    emit("model_download_complete", path=str(MODEL_ROOT), files=len(ARTIFACTS), shards=len(shards))


def verify_student():
    prepare_paths()
    if Path(sys.prefix).resolve() != ENV_ROOT.resolve():
        raise RuntimeError("Run verification with the independent student environment.")
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_PACKAGES}
    for name, expected in EXPECTED_PACKAGES.items():
        if versions[name].split("+")[0] != expected:
            raise RuntimeError(f"Unexpected version for {name}: {versions[name]}")
    import torch
    from datasets import Dataset
    from math_verify import parse, verify as verify_math
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    gold = parse(r"\boxed{\frac{1}{2}}")
    equivalent = parse(r"\boxed{\frac{2}{4}}")
    incorrect = parse(r"\boxed{\frac{1}{3}}")
    if not gold or not equivalent or not incorrect:
        raise RuntimeError("The symbolic evaluator could not parse its smoke-test cases.")
    if not verify_math(gold, equivalent) or verify_math(gold, incorrect):
        raise RuntimeError("The symbolic evaluator failed its positive or negative check.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and BF16 are required for this setup.")
    manifest = json.loads((SETUP_ROOT / "model_manifest.json").read_text(encoding="utf-8"))
    if manifest["model_id"] != MODEL_ID or manifest["modelscope_revision"] != MS_REVISION:
        raise RuntimeError("Unexpected checkpoint manifest.")
    for name, expected in ARTIFACTS.items():
        if not artifact_valid(MODEL_ROOT / name, expected):
            raise RuntimeError(f"Checkpoint integrity check failed: {name}")
    emit("imports_verified", packages=versions, cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(0), sft_trainer_imported=True)
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ROOT, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ROOT, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", local_files_only=True, trust_remote_code=False,
    )
    model.eval()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Reply with exactly the word READY."}],
        tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        generated = model.generate(
            **encoded, max_new_tokens=16, do_sample=False,
            temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    reply = tokenizer.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
    if not reply.strip():
        raise RuntimeError("The local model returned an empty smoke-test response.")
    emit("generation_verified", response=reply, benchmark=False)
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=4, lora_alpha=8, lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"], bias="none",
    ))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    labels_path = PROJECT_ROOT / "day1_train_structured.jsonl"
    entry = json.loads(labels_path.read_text(encoding="utf-8").splitlines()[0])
    source_path = PROJECT_ROOT / "ContextMATH" / "data" / "MATH-500" / "SG.jsonl"
    source = next(json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines()
                  if json.loads(line)["id"] == entry["source_id"])
    sections = ["objects_and_variables", "domains_and_ranges", "relations_and_constraints", "objective"]
    target = "\n\n".join(key + ":\n" + "\n".join(entry["structured_label"][key]) for key in sections)
    instruction = "Convert the scenario into a mathematical formulation with objects, domains, constraints and objective. Do not solve it.\n\n" + source["question"]
    messages = [{"role": "user", "content": instruction}]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": target}],
        tokenize=False, add_generation_prompt=False,
    )
    full_text = full_text.rstrip()
    prefix = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    batch = tokenizer(full_text, add_special_tokens=False, return_tensors="pt")
    if batch["input_ids"][0, :len(prefix)].tolist() != prefix:
        raise RuntimeError("The training completion does not align with the generation prefix.")
    if batch["input_ids"].shape[1] > 2048:
        raise RuntimeError("Smoke-test example would exceed the planned sequence length.")
    batch = batch.to("cuda")
    labels = batch["input_ids"].clone()
    labels[:, :len(prefix)] = -100
    target_tokens = int((labels != -100).sum().item())
    if target_tokens == 0:
        raise RuntimeError("The completion loss mask is empty.")
    probe_dataset = Dataset.from_list([
        {"prompt": prompt_text, "completion": full_text[len(prompt_text):]}
    ])
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, train_dataset=probe_dataset,
        args=SFTConfig(
            output_dir=str(SETUP_ROOT / "trainer-smoke"), max_length=2048,
            packing=False, completion_only_loss=True, per_device_train_batch_size=1,
            bf16=True, report_to="none", save_strategy="no", logging_strategy="no",
            do_train=False,
        ),
    )
    sft_batch = next(iter(trainer.get_train_dataloader()))
    if not torch.equal(sft_batch["input_ids"].to("cuda"), batch["input_ids"]):
        raise RuntimeError("TRL preprocessing changed the expected smoke-test tokens.")
    if not torch.equal(sft_batch["labels"].to("cuda"), labels):
        raise RuntimeError("TRL did not produce the expected completion-only loss mask.")
    model.train()
    model.zero_grad(set_to_none=True)
    loss = model(**sft_batch).loss
    if not torch.isfinite(loss):
        raise RuntimeError("The smoke-test loss is not finite.")
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not grads or not all(torch.isfinite(g).all().item() for g in grads):
        raise RuntimeError("LoRA gradients are missing or not finite.")
    if not any(torch.count_nonzero(g).item() for g in grads):
        raise RuntimeError("All adapter gradients are zero.")
    result = {
        "model_id": MODEL_ID, "model_path": str(MODEL_ROOT), "packages": versions,
        "python": sys.version.split()[0], "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "bf16_supported": True,
        "local_generation_passed": True, "generation_response": reply,
        "single_batch_lora_backward_passed": True,
        "trl_completion_mask_passed": True, "math_verify_smoke_passed": True,
        "prompt_tokens": len(prefix), "completion_tokens": target_tokens,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "peak_allocated_GiB": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
        "formal_training_performed": False, "optimizer_steps": 0,
    }
    write_json(SETUP_ROOT / "student_environment_check.json", result)
    emit("student_setup_verified", **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["environment", "download", "verify"])
    parser.add_argument(
        "--package-index-url", default="https://pypi.org/simple",
        choices=["https://pypi.org/simple", "https://mirrors.aliyun.com/pypi/simple"],
    )
    args = parser.parse_args()
    if args.phase == "environment":
        install_environment(args.package_index_url)
    else:
        {"download": download_model, "verify": verify_student}[args.phase]()
