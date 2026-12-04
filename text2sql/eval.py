"""Scores a model on held-out text-to-SQL questions by execution match, over several sampling seeds.

The eval questions come from the held-out domains, which training never sees, and are rebuilt from database seeds,
so a new --first-seed gives fresh databases and questions. Point it at any OpenAI-compatible endpoint:

    python -m text2sql.eval --base-url http://localhost:8000/v1 --model openai/gpt-oss-20b --out results/base.json
"""

import argparse
import json
import logging
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from text2sql.client import ChatClient, add_client_args
from text2sql.dataset import DEFAULT_FIRST_SEED, build_split, db_path_of, read_questions
from text2sql.questions import hard_templates
from text2sql.reward import score

logger = logging.getLogger(__name__)

EVAL_DBS = 40
EVAL_PER_DB = 10


def _run_one(client: ChatClient, row: dict, seed: int) -> dict:
    try:
        reply = client.complete(row["prompt"], seed=seed)
    except RuntimeError as error:
        return {"id": row["id"], "seed": seed, "reward": 0.0, "status": "api_error", "detail": str(error)}
    verdict = score(db_path_of(row), row["sql"], row["ordered"], reply.content)
    return {
        "id": row["id"],
        "seed": seed,
        "template": row["template"],
        "domain": row["domain"],
        "reward": verdict.reward,
        "status": verdict.status,
        "sql": verdict.sql,
        "detail": verdict.detail,
        "finish_reason": reply.finish_reason,
        "completion_tokens": reply.completion_tokens,
        "content": reply.content,
        # the end of the reasoning shows how a reply that never answered went wrong
        "reasoning_tail": (reply.reasoning or "")[-1500:],
        "reasoning_chars": len(reply.reasoning or ""),
    }


def _accuracy(results: list[dict]) -> float:
    return round(100.0 * sum(r["reward"] for r in results) / len(results), 2) if results else 0.0


def summarize(results: list[dict], seeds: list[int]) -> dict:
    per_seed = [_accuracy([r for r in results if r["seed"] == s]) for s in seeds]
    hard = hard_templates()
    hard_per_seed = [_accuracy([r for r in results if r["seed"] == s and r.get("template") in hard]) for s in seeds]
    by = lambda key: {k: _accuracy(v) for k, v in sorted(_group(results, key).items())}  # noqa: E731
    tokens = [r["completion_tokens"] for r in results if r.get("completion_tokens")]
    return {
        "accuracy": round(statistics.mean(per_seed), 2),
        "accuracy_std": round(statistics.stdev(per_seed), 2) if len(per_seed) > 1 else 0.0,
        "accuracy_per_seed": dict(zip(map(str, seeds), per_seed, strict=True)),
        "accuracy_hard": round(statistics.mean(hard_per_seed), 2),
        "accuracy_hard_std": round(statistics.stdev(hard_per_seed), 2) if len(seeds) > 1 else 0.0,
        "hard_questions": len({r["id"] for r in results if r.get("template") in hard}),
        "questions": len({r["id"] for r in results}),
        "by_template": by("template"),
        "by_domain": by("domain"),
        "status": dict(Counter(r["status"] for r in results)),
        "truncated": sum(r.get("finish_reason") == "length" for r in results),
        "mean_completion_tokens": round(statistics.mean(tokens), 1) if tokens else None,
    }


def _group(results: list[dict], key: str) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for r in results:
        groups[r.get(key, "?")].append(r)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--questions", type=Path, help="a question file; by default the eval split is built from seeds"
    )
    parser.add_argument("--dbs", type=int, default=EVAL_DBS)
    parser.add_argument("--per-db", type=int, default=EVAL_PER_DB)
    parser.add_argument("--first-seed", type=int, default=DEFAULT_FIRST_SEED["eval"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="sampling seeds, one pass each")
    parser.add_argument("--limit", type=int, help="score only the first N questions")
    parser.add_argument("--out", type=Path, required=True, help="summary JSON; per-reply results go beside it")
    add_client_args(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = (
        read_questions(args.questions)
        if args.questions
        else build_split("eval", args.dbs, args.per_db, args.first_seed)
    )
    rows = rows[: args.limit] if args.limit else rows
    client = ChatClient.from_args(args)
    jobs = [(row, seed) for seed in args.seeds for row in rows]
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(lambda job: _run_one(client, *job), jobs))

    summary = {"model": args.model, "reasoning_effort": args.reasoning_effort, **summarize(results, args.seeds)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    with open(args.out.with_suffix(".replies.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    headline = ("model", "accuracy", "accuracy_std", "accuracy_hard", "hard_questions", "status", "truncated")
    logger.info(json.dumps({k: summary[k] for k in headline}, indent=2))


if __name__ == "__main__":
    main()
