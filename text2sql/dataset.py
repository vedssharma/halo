"""Builds question sets: train on the training domains, eval on the held-out ones, each from a range of database
seeds. The same arguments always give the same questions; new seeds give fresh databases and questions.

    python -m text2sql.dataset --split train --dbs 400 --per-db 12 --templates hard --out data/text2sql/train.jsonl
    python -m text2sql.dataset --split eval --dbs 40 --per-db 10 --first-seed 1000000 --out data/text2sql/eval.jsonl
"""

import argparse
import json
import logging
import random
import sqlite3
from collections import Counter
from collections.abc import Collection
from pathlib import Path

from text2sql.dbgen import GENERATOR_VERSION, database_path, schema_ddl
from text2sql.domains import DOMAINS, EVAL_DOMAINS, TRAIN_DOMAINS
from text2sql.questions import TEMPLATES, generate_questions, hard_templates
from text2sql.schema import Domain

logger = logging.getLogger(__name__)

SPLITS = {"train": TRAIN_DOMAINS, "eval": EVAL_DOMAINS}
DEFAULT_FIRST_SEED = {"train": 0, "eval": 1_000_000}


def build_prompt(domain: Domain, question: str) -> list[dict[str, str]]:
    content = (
        f"Below is the schema of a SQLite database for {domain.description}.\n\n"
        f"```sql\n{schema_ddl(domain)}\n```\n\n"
        f"Question: {question}\n\n"
        "Write one SQLite query that answers the question. Return only the columns the question asks for, in the "
        "order it lists them. Put the final query in a ```sql code block."
    )
    return [{"role": "user", "content": content}]


def build_split(
    split: str, dbs: int, per_db: int, first_seed: int, templates: Collection[str] | None = None
) -> list[dict]:
    domains = SPLITS[split]
    rows = []
    for i in range(dbs):
        domain = domains[i % len(domains)]
        seed = first_seed + i
        rng = random.Random(f"questions:{domain.name}:{seed}:{GENERATOR_VERSION}")
        with sqlite3.connect(database_path(domain.name, seed)) as conn:
            questions = generate_questions(domain, conn, rng, per_db, templates=templates)
        conn.close()
        for j, q in enumerate(questions):
            rows.append(
                {
                    "id": f"{split}-{domain.name}-s{seed}-q{j}",
                    "split": split,
                    "domain": domain.name,
                    "db_seed": seed,
                    **q.to_dict(),
                    "prompt": build_prompt(domain, q.question),
                }
            )
    return rows


def parse_templates(spec: str | None) -> frozenset[str] | None:
    if not spec:
        return None
    names = hard_templates() if spec == "hard" else frozenset(s.strip() for s in spec.split(","))
    if unknown := names - set(TEMPLATES):
        raise SystemExit(f"unknown templates: {sorted(unknown)}")
    return names


def read_questions(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def db_path_of(row: dict) -> Path:
    return database_path(row["domain"], row["db_seed"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=sorted(SPLITS), required=True)
    parser.add_argument("--dbs", type=int, required=True, help="number of databases, spread over the split's domains")
    parser.add_argument("--per-db", type=int, default=10, help="questions per database")
    parser.add_argument("--first-seed", type=int, help="first database seed (train 0, eval 1000000 by default)")
    parser.add_argument(
        "--templates", help="'hard' for the multi-step templates only, or a comma-separated list; all by default"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    first_seed = DEFAULT_FIRST_SEED[args.split] if args.first_seed is None else args.first_seed
    rows = build_split(args.split, args.dbs, args.per_db, first_seed, parse_templates(args.templates))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    logger.info("wrote %d questions to %s", len(rows), args.out)
    for name, n in sorted(Counter(r["template"] for r in rows).items()):
        logger.info("  %-28s %d", name, n)
    assert {r["domain"] for r in rows} <= {d.name for d in SPLITS[args.split]}
    assert all(r["domain"] in DOMAINS for r in rows)


if __name__ == "__main__":
    main()
