"""Builds a supervised fine-tuning set from the model's own correct answers (rejection-sampling fine-tuning).

Every offline-GRPO run on these groups lowered accuracy, and the push down on wrong completions was the one thing they
shared. This trains on right answers only: from each question, up to `--per-mixed` correct completions where some of
its completions were wrong (the questions the model finds hard) and up to `--per-solved` where all were right. Each row
is a conversation, the prompt then one assistant turn with its reasoning in `thinking`, tagged with the reasoning
effort it was sampled at. Completions carrying leaked gpt-oss control tokens are skipped.

    python -m text2sql.prepare_sft --groups data/text2sql/groups-hard.jsonl --out data/text2sql/train-sft.jsonl
"""

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

from text2sql.prepare_training import _clean

logger = logging.getLogger(__name__)


def sft_rows(group: dict, per_mixed: int, per_solved: int, reasoning_effort: str, rng: random.Random) -> list[dict]:
    right = [
        c for c, r in zip(group["completions"], group["rewards"], strict=True) if r == 1.0 and all(map(_clean, c))
    ]
    take = per_solved if len(right) == len(group["rewards"]) else per_mixed
    return [
        {"messages": group["prompt"] + completion, "reasoning_effort": reasoning_effort}
        for completion in rng.sample(right, min(take, len(right)))
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", type=Path, required=True, help="the output of text2sql.collect")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--per-mixed", type=int, default=2, help="correct answers kept per question the model can miss"
    )
    parser.add_argument("--per-solved", type=int, default=1, help="correct answers kept per question it always solves")
    parser.add_argument("--reasoning-effort", default="low", help="the effort the completions were sampled at")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rng = random.Random(args.seed)
    rows, templates = [], Counter()
    with open(args.groups) as src:
        for line in src:
            if not line.strip():
                continue
            group = json.loads(line)
            new = sft_rows(group, args.per_mixed, args.per_solved, args.reasoning_effort, rng)
            rows += new
            templates[group["template"]] += len(new)
    rng.shuffle(rows)
    with open(args.out, "w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    logger.info("wrote %d conversations to %s", len(rows), args.out)
    for name, n in templates.most_common():
        logger.info("  %-30s %d", name, n)


if __name__ == "__main__":
    main()
