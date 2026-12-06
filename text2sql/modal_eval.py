"""Runs text2sql.serve_eval, the submission's eval command, on one Modal B200 in Halo's vLLM image.

serve_eval.py holds the eval itself (server flags, template, sampling, scoring); this file only puts it on a Modal GPU
with the model cache and checkpoints of the halo-runs Volume, and reports how long the whole command took.

    export MODAL_IMAGE_BUILDER_VERSION=2025.06
    modal run text2sql/modal_eval.py --name base --model unsloth/gpt-oss-20b-BF16
    modal run text2sql/modal_eval.py --name v1 --model /mnt/halo/checkpoints/v1/checkpoint-302

Results land in data/text2sql/evals/<name>.json (and .replies.jsonl beside it) and on the Volume under /evals.
"""

import json
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
REPO = Path(__file__).resolve().parent.parent
VOLUME_ROOT = Path("/mnt/halo")

app = modal.App("halo-text2sql-eval")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # The image ships python3 only; Modal reads the interpreter's version through `python`.
    .run_commands('python3 --version && ln -sf "$(command -v python3)" /usr/local/bin/python && python --version')
    .env({"HF_HOME": f"{VOLUME_ROOT}/hf", "PYTHONPATH": "/root"})
    # The same layout as the repository, so text2sql.serve_eval finds the template where a checkout has it.
    .add_local_file(
        REPO / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja",
        "/root/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
    )
    .add_local_dir(REPO / "text2sql", "/root/text2sql", ignore=["__pycache__", "*.pyc"])
)


@app.function(image=image, gpu="B200", volumes={str(VOLUME_ROOT): volume}, timeout=2 * 3600)
def evaluate(name: str, model: str, seeds: str = "0 1 2") -> dict:
    import time  # noqa: PLC0415

    from text2sql.serve_eval import serve_and_score  # noqa: PLC0415 - the package is in the remote image

    start = time.monotonic()
    out = VOLUME_ROOT / "evals" / f"{name}.json"
    summary = serve_and_score(model, out, [int(s) for s in seeds.split()])
    summary["wall_minutes"] = round((time.monotonic() - start) / 60, 1)
    volume.commit()
    return {"summary": summary, "replies": out.with_suffix(".replies.jsonl").read_text()}


@app.local_entrypoint()
def main(name: str, model: str, seeds: str = "0 1 2") -> None:
    result = evaluate.remote(name=name, model=model, seeds=seeds)
    local = REPO / "data" / "text2sql" / "evals" / f"{name}.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps(result["summary"], indent=2) + "\n")
    local.with_suffix(".replies.jsonl").write_text(result["replies"])
    keys = ("accuracy", "accuracy_std", "accuracy_hard", "accuracy_hard_std", "questions", "status", "truncated")
    keys += ("wall_minutes",)
    print(json.dumps({k: result["summary"][k] for k in keys}, indent=2))  # noqa: T201
    print(f"wrote {local}")  # noqa: T201
