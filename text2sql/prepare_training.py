"""Turns collected groups into the file Halo's offline GRPO trains on.

Keeps only the groups where some completions matched and some did not, since a group whose completions all scored
alike has zero advantage and teaches nothing. Drops any completion that carries raw gpt-oss control tokens such as
<|message|> (the API occasionally leaks them into the reasoning), and writes only the columns Halo reads, plus each
row's reasoning effort so the chat template renders the same `Reasoning: low` the completions were sampled under.

    python -m text2sql.prepare_training --groups data/text2sql/groups-hard.jsonl \\
        --out data/text2sql/train-offline-grpo.jsonl
"""

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)

_CONTROL_TOKEN = re.compile(r"<\|[a-z_]+\|>")


def _clean(message: dict) -> bool:
    return not any(_CONTROL_TOKEN.search(message.get(field) or "") for field in ("content", "thinking"))


def prepare(group: dict, reasoning_effort: str) -> dict | None:
    """The training row for one group, or None if it has nothing to teach."""
    kept = [(c, r) for c, r in zip(group["completions"], group["rewards"], strict=True) if all(map(_clean, c))]
    rewards = [r for _, r in kept]
    if len(kept) < 2 or len(set(rewards)) < 2:
        return None
    return {
        "prompt": group["prompt"],
        "completions": [c for c, _ in kept],
        "rewards": rewards,
        "reasoning_effort": reasoning_effort,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", type=Path, required=True, help="the output of text2sql.collect")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reasoning-effort", default="low", help="the effort the completions were sampled at")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    kept, dropped, templates, completions = 0, 0, Counter(), 0
    with open(args.groups) as src, open(args.out, "w") as out:
        for line in src:
            if not line.strip():
                continue
            group = json.loads(line)
            row = prepare(group, args.reasoning_effort)
            if row is None:
                dropped += 1
                continue
            out.write(json.dumps(row) + "\n")
            kept += 1
            completions += len(row["completions"])
            templates[group["template"]] += 1
    logger.info("kept %d groups (%d completions), dropped %d with nothing to teach", kept, completions, dropped)
    for name, n in templates.most_common():
        logger.info("  %-30s %d", name, n)


if __name__ == "__main__":
    main()
