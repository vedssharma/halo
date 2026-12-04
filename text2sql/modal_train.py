"""Runs the text2sql offline-GRPO training on one Modal node of 8 B200s, with Halo 1.3.0 from its prebuilt image.

One-time setup (from the repo root):

    uv tool install modal && modal setup
    python -m text2sql.prepare_training --groups data/text2sql/groups-hard.jsonl \\
        --out data/text2sql/train-offline-grpo.jsonl
    modal volume create --version=2 halo-runs
    modal volume put halo-runs data/text2sql/train-offline-grpo.jsonl /data/text2sql/train-offline-grpo.jsonl

Then, cheapest first:

    export MODAL_IMAGE_BUILDER_VERSION=2025.06                    # Halo's guide asks for this builder
    modal run text2sql/modal_train.py::download_model             # CPU only: model weights onto the Volume
    modal run text2sql/modal_train.py::check                      # CPU only: are the data and weights there?
    modal run text2sql/modal_train.py --run-name smoke --max-steps 3   # 8x B200 for a few minutes
    modal run text2sql/modal_train.py --run-name v1               # the full run, about 300 steps

To log to W&B, `modal secret create wandb-secret WANDB_API_KEY=...`, add it to `train`'s secrets and set
`report_to: wandb` in the config. The model is public, so no Hugging Face token is needed; downloading it on CPU
first keeps 8 B200s from idling through a 40 GB download. Checkpoints land on the Volume under /checkpoints/<run-name>; list them with `modal volume ls halo-runs /checkpoints`.
Like every Modal job in Halo's guide (human-docs/modal.md), this runs the Halo inside the image, not this checkout.
"""

import json
import os
import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
CONFIG = Path(__file__).parent / "configs" / "offline-grpo-gptoss-20b-text2sql.yaml"
REMOTE_CONFIG = "/configs/offline-grpo-gptoss-20b-text2sql.yaml"
VOLUME_ROOT = Path("/mnt/halo")
DATA = VOLUME_ROOT / "data" / "text2sql" / "train-offline-grpo.jsonl"
SMOKE_MINUTES = 40  # time limit for a run with --max-steps
FULL_MINUTES = 120  # time limit for a full run; the smoke test predicts about 25 minutes
MODEL = "unsloth/gpt-oss-20b-BF16"  # must match model_name_or_path in the config
HF_ENV = {"HF_HOME": f"{VOLUME_ROOT}/hf", "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets"}

app = modal.App("halo-text2sql-offline-grpo")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    # The typing_extensions and aiohttp pins matter only on Modal's legacy Image Builder (human-docs/modal.md).
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            **HF_ENV,
            "TMPDIR": f"{VOLUME_ROOT}/tmp",
            "HALO_DATA_ROOT": str(VOLUME_ROOT),
        }
    )
    .add_local_file(CONFIG, REMOTE_CONFIG)
)


@app.function(image=modal.Image.debian_slim(), volumes={str(VOLUME_ROOT): volume}, timeout=600)
def check() -> dict:
    """Reads the training file and the model weights on the Volume and reports them, without any GPU."""
    if not DATA.exists():
        raise SystemExit(f"{DATA} is not on the Volume: run the `modal volume put` line in this file's docstring")
    groups = completions = 0
    with open(DATA) as f:
        for n, line in enumerate(f, 1):
            row = json.loads(line)
            if set(row) != {"prompt", "completions", "rewards", "reasoning_effort"}:
                raise SystemExit(f"row {n} has columns {sorted(row)}")
            if len(row["completions"]) != len(row["rewards"]) or len(set(row["rewards"])) < 2:
                raise SystemExit(f"row {n} is malformed or has nothing to teach")
            groups += 1
            completions += len(row["completions"])
    snapshots = VOLUME_ROOT / "hf" / "hub" / f"models--{MODEL.replace('/', '--')}" / "snapshots"
    weights = list(snapshots.rglob("*.safetensors")) if snapshots.exists() else []
    report = {
        "groups": groups,
        "completions": completions,
        "data_bytes": DATA.stat().st_size,
        "model_shards": len(weights),
        "model_gb": round(sum(f.stat().st_size for f in weights) / 1e9, 1),  # stat follows the cache's symlinks
    }
    print(json.dumps(report))  # noqa: T201 - Modal streams stdout to the caller
    return report


@app.function(
    image=modal.Image.debian_slim().pip_install("huggingface_hub>=0.34").env(HF_ENV),
    volumes={str(VOLUME_ROOT): volume},
    cpu=4,
    timeout=3600,
)
def download_model() -> str:
    """Puts the model's weights in the Volume's Hugging Face cache, where the training run's loader finds them."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - installed only in the remote image

    path = snapshot_download(MODEL)
    volume.commit()
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    return f"{MODEL}: {size / 1e9:.1f} GB at {path}"


@app.function(image=image, gpu="B200:8", volumes={str(VOLUME_ROOT): volume}, timeout=6 * 3600)
def train(run_name: str, max_steps: int = 0) -> int:
    for subdir in ("hf/datasets", "tmp", "checkpoints"):
        (VOLUME_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    if not DATA.exists():
        raise SystemExit(f"{DATA} is not on the Volume: upload it before starting GPUs")

    output_dir = VOLUME_ROOT / "checkpoints" / run_name
    command = [
        "torchrun",
        "--nproc_per_node=8",
        "scripts/training/grpo/offline.py",
        REMOTE_CONFIG,
        f"--output_dir={output_dir}",
    ]
    if max_steps:
        command += [f"--max_steps={max_steps}", f"--save_steps={max_steps}", f"--eval_steps={max_steps}"]
    os.chdir("/workspace")
    print(" ".join(command), flush=True)  # noqa: T201 - Modal streams stdout to the caller
    # A run still going far past its expected length has hung; stop paying for 8 idle GPUs.
    minutes = SMOKE_MINUTES if max_steps else FULL_MINUTES
    try:
        return subprocess.run(command, check=False, timeout=minutes * 60).returncode
    except subprocess.TimeoutExpired:
        print(f"stopped after {minutes} minutes: the run should have finished by now", flush=True)  # noqa: T201
        return 124
    finally:
        volume.commit()


@app.local_entrypoint()
def main(run_name: str, max_steps: int = 0) -> None:
    returncode = train.remote(run_name=run_name, max_steps=max_steps)
    if returncode != 0:
        raise SystemExit(returncode)
    print(f"done: checkpoints in the halo-runs Volume under /checkpoints/{run_name}")  # noqa: T201 - Modal streams stdout to the caller
