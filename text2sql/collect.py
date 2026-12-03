"""Samples several replies per training question, scores each by execution match and writes Halo offline-GRPO rows:
one row per question, with its prompt, its completions and their rewards. The reasoning goes in each completion's
`thinking` key, which Halo's gpt-oss chat template renders as the analysis channel.

Rerunning with the same --out skips the questions already written, so an interrupted run resumes.

    python -m text2sql.collect --questions data/text2sql/train.jsonl --n 8 --out data/text2sql/groups.jsonl \\
        --base-url https://openrouter.ai/api/v1 --model openai/gpt-oss-20b --api-key-env OPENROUTER_API_KEY \\
        --style openrouter
"""

import argparse
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from text2sql.client import ChatClient, add_client_args
from text2sql.dataset import db_path_of, read_questions
from text2sql.reward import score

logger = logging.getLogger(__name__)


def _collect_group(client: ChatClient, row: dict, n: int) -> dict:
    completions, rewards, statuses = [], [], []
    for i in range(n):
        reply = client.complete(row["prompt"], seed=i)
        verdict = score(db_path_of(row), row["sql"], row["ordered"], reply.content)
        message = {"role": "assistant", "content": reply.content or ""}
        if reply.reasoning:
            message["thinking"] = reply.reasoning
        completions.append([message])
        rewards.append(verdict.reward)
        statuses.append(verdict.status)
    return {
        "id": row["id"],
        "template": row["template"],
        "domain": row["domain"],
        "prompt": row["prompt"],
        "completions": completions,
        "rewards": rewards,
        "statuses": statuses,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--n", type=int, default=8, help="completions per question")
    parser.add_argument("--limit", type=int, help="collect only the first N questions")
    parser.add_argument("--out", type=Path, required=True)
    add_client_args(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = read_questions(args.questions)[: args.limit] if args.limit else read_questions(args.questions)
    done = set()
    if args.out.exists():
        with open(args.out) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    todo = [r for r in rows if r["id"] not in done]
    logger.info("%d questions already collected, %d to go", len(done), len(todo))
    client = ChatClient.from_args(args)
    failures, rates = 0, Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as out, ThreadPoolExecutor(args.concurrency) as pool:
        futures = {pool.submit(_collect_group, client, row, args.n): row for row in todo}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                group = future.result()
            except RuntimeError as error:
                failures += 1
                logger.info("skipped %s: %s", futures[future]["id"], error)
                continue
            out.write(json.dumps(group) + "\n")
            out.flush()
            solved = sum(group["rewards"])
            rates["all" if solved == args.n else "none" if solved == 0 else "mixed"] += 1
            if i % 25 == 0:
                logger.info("%d/%d groups: %s", i, len(todo), dict(rates))
    logger.info("done: %s, %d failed (rerun to retry them)", dict(rates), failures)


if __name__ == "__main__":
    main()
