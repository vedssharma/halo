"""Scores a model on the held-out text-to-SQL eval by serving it with vLLM on one Modal B200.

The base model and every trained checkpoint go through this same harness, so a difference in accuracy comes from the
weights, not from the server. It uses Halo's vLLM image, whose patches make gpt-oss generate coherently with vLLM's
harmony pipeline off, the harmony template training rendered with, and Halo's reasoning parser, which splits the
analysis channel from the final answer so only the answer is graded.

    export MODAL_IMAGE_BUILDER_VERSION=2025.06
    modal run text2sql/modal_eval.py --name base --model unsloth/gpt-oss-20b-BF16
    modal run text2sql/modal_eval.py --name v1 --model /mnt/halo/checkpoints/v1/checkpoint-302

Results land in data/text2sql/evals/<name>.json (and .replies.jsonl beside it) and on the Volume under /evals.
"""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
REPO = Path(__file__).resolve().parent.parent
TEMPLATE = "/templates/gpt-oss-harmony.jinja"
VOLUME_ROOT = Path("/mnt/halo")
PORT = 8000
SERVED_NAME = "model"
REASONING_EFFORT = "low"  # the effort the base model was measured at and the training data was sampled at
HEALTH_MINUTES = 20
EVAL_MINUTES = 60

app = modal.App("halo-text2sql-eval")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # The image ships python3 only; Modal reads the interpreter's version through `python`.
    .run_commands('python3 --version && ln -sf "$(command -v python3)" /usr/local/bin/python && python --version')
    .env({"HF_HOME": f"{VOLUME_ROOT}/hf", "PYTHONPATH": "/root"})
    .add_local_file(REPO / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja", TEMPLATE)
    .add_local_dir(REPO / "text2sql", "/root/text2sql", ignore=["__pycache__", "*.pyc"])
)


def _post(path: str, body: dict) -> dict:
    request = urllib.request.Request(
        f"http://localhost:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def _wait_until_healthy(server: subprocess.Popen) -> None:
    deadline = time.monotonic() + HEALTH_MINUTES * 60
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit(f"vLLM exited with code {server.returncode} before it was healthy")
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5):
                return
        except OSError:
            time.sleep(5)
    raise SystemExit(f"vLLM was not healthy after {HEALTH_MINUTES} minutes")


def _rendered_prompt_check() -> str:
    """The start of the prompt vLLM renders for one eval question, to confirm the template and effort level."""
    messages = [{"role": "user", "content": "Question: how many rows?"}]
    kwargs = {"reasoning_effort": REASONING_EFFORT}
    tokens = _post(
        "/tokenize",
        {"model": SERVED_NAME, "messages": messages, "chat_template_kwargs": kwargs, "add_generation_prompt": True},
    )["tokens"]
    text = _post("/detokenize", {"model": SERVED_NAME, "tokens": tokens})["prompt"]
    if f"Reasoning: {REASONING_EFFORT}" not in text:
        raise SystemExit(f"the rendered prompt does not set reasoning effort {REASONING_EFFORT}:\n{text}")
    return text


@app.function(image=image, gpu="B200", volumes={str(VOLUME_ROOT): volume}, timeout=2 * 3600)
def evaluate(name: str, model: str, seeds: str = "0 1 2") -> dict:
    server = subprocess.Popen(
        [
            "vllm",
            "serve",
            model,
            f"--served-model-name={SERVED_NAME}",
            f"--port={PORT}",
            "--max-model-len=8192",
            "--gpu-memory-utilization=0.90",
            "--moe-backend=triton",  # Halo's compose default for its vLLM image
            f"--chat-template={TEMPLATE}",
            "--reasoning-parser-plugin=/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser=openai_gptoss",
        ]
    )
    try:
        _wait_until_healthy(server)
        rendered = _rendered_prompt_check()
        print("rendered prompt starts:", rendered[:300].replace("\n", "\\n"), flush=True)  # noqa: T201
        out = VOLUME_ROOT / "evals" / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        extra = {"chat_template_kwargs": {"reasoning_effort": REASONING_EFFORT}}
        subprocess.run(
            [
                "python3",
                "-m",
                "text2sql.eval",
                "--out",
                str(out),
                "--seeds",
                *seeds.split(),
                "--base-url",
                f"http://localhost:{PORT}/v1",
                "--model",
                SERVED_NAME,
                "--api-key-env",
                "UNSET_KEY",
                "--style",
                "openai",
                "--reasoning-effort",
                REASONING_EFFORT,
                "--extra-body",
                json.dumps(extra),
                "--concurrency",
                "64",
            ],
            check=True,
            cwd="/root",
            timeout=EVAL_MINUTES * 60,
        )
        volume.commit()
        summary = json.loads(out.read_text())
        return {
            "summary": {"served": model, **summary},
            "replies": out.with_suffix(".replies.jsonl").read_text(),
        }
    finally:
        server.terminate()


@app.local_entrypoint()
def main(name: str, model: str, seeds: str = "0 1 2") -> None:
    result = evaluate.remote(name=name, model=model, seeds=seeds)
    local = REPO / "data" / "text2sql" / "evals" / f"{name}.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps(result["summary"], indent=2) + "\n")
    local.with_suffix(".replies.jsonl").write_text(result["replies"])
    keys = ("accuracy", "accuracy_std", "accuracy_hard", "accuracy_hard_std", "questions", "status", "truncated")
    print(json.dumps({k: result["summary"][k] for k in keys}, indent=2))  # noqa: T201
    print(f"wrote {local}")  # noqa: T201
