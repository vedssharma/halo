"""Serves a model with vLLM and scores it on the held-out text-to-SQL eval: the one eval command of this submission.

Run it from the repository root inside Halo's public vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0)
on one GPU. It needs no token: the model is a public Hub ID or a local checkpoint, and the eval questions and their
SQLite databases are rebuilt from seeds by text2sql.dataset.

    python3 -m text2sql.serve_eval --model unsloth/gpt-oss-20b-BF16 --out /tmp/text2sql-eval/base.json
    python3 -m text2sql.serve_eval --model <trained checkpoint> --out /tmp/text2sql-eval/sft.json

The base model and every trained checkpoint go through this same server, template and sampling settings, so a
difference in accuracy comes from the weights. vLLM's harmony pipeline is off in Halo's image; Halo's reasoning parser
splits the analysis channel from the final answer, so only the answer is graded. The summary goes to --out and the
per-reply results beside it.
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
REASONING_PARSER = "/opt/gpt_oss_reasoning_parser.py"  # ships in Halo's vLLM image
PORT = 8000
SERVED_NAME = "model"
REASONING_EFFORT = "low"  # the effort the base model was measured at and the training data was sampled at
HEALTH_MINUTES = 20
EVAL_MINUTES = 60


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


def serve_and_score(model: str, out: Path, seeds: list[int], template: Path = TEMPLATE) -> dict:
    """Starts vLLM on `model`, scores it over `seeds`, stops the server and returns the summary written to `out`."""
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
            f"--chat-template={template}",
            f"--reasoning-parser-plugin={REASONING_PARSER}",
            "--reasoning-parser=openai_gptoss",
        ]
    )
    try:
        _wait_until_healthy(server)
        rendered = _rendered_prompt_check()
        print("rendered prompt starts:", rendered[:300].replace("\n", "\\n"), flush=True)  # noqa: T201
        out.parent.mkdir(parents=True, exist_ok=True)
        extra = {"chat_template_kwargs": {"reasoning_effort": REASONING_EFFORT}}
        subprocess.run(
            [
                sys.executable,
                "-m",
                "text2sql.eval",
                "--out",
                str(out),
                "--seeds",
                *map(str, seeds),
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
            cwd=REPO,
            timeout=EVAL_MINUTES * 60,
        )
        return {"served": model, **json.loads(out.read_text())}
    finally:
        server.terminate()
        server.wait(timeout=120)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub ID or local path of the model to serve")
    parser.add_argument("--out", type=Path, required=True, help="summary JSON; keep it outside the repository")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="sampling seeds, one pass each")
    args = parser.parse_args()
    start = time.monotonic()
    summary = serve_and_score(args.model, args.out, args.seeds)
    keys = ("accuracy", "accuracy_std", "accuracy_hard", "accuracy_hard_std", "questions", "status", "truncated")
    print(json.dumps({k: summary[k] for k in keys}, indent=2))  # noqa: T201
    print(f"wrote {args.out} in {(time.monotonic() - start) / 60:.1f} minutes")  # noqa: T201


if __name__ == "__main__":
    main()
