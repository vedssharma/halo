"""Builds a domain's SQLite database from a seed. The same (domain, seed) always gives the same file, so databases are
rebuilt on demand instead of being stored."""

import os
import random
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from text2sql.domains import DOMAINS
from text2sql.schema import Domain, Table

# Bump when a change to the generators or domains changes the rows a seed produces.
GENERATOR_VERSION = 1
FK_PARENT_SHARE = 0.85  # children reference this share of the parent rows, so some parents have no children
NAME_RETRIES = 50


def default_cache_dir() -> Path:
    return Path(os.environ.get("TEXT2SQL_CACHE", Path(tempfile.gettempdir()) / "text2sql-dbs"))


def schema_ddl(domain: Domain) -> str:
    """The CREATE TABLE statements a prompt shows, with each column's meaning as a comment."""
    blocks = []
    for table in domain.tables:
        lines = []
        for column in table.columns:
            line = f"  {column.name} {column.sql_type}"
            if column.role == "pk":
                line += " PRIMARY KEY"
            lines.append((line, column.comment()))
        lines += [
            (f"  FOREIGN KEY ({c.name}) REFERENCES {c.references}({domain.table(c.references).pk.name})", "")
            for c in table.fks()
        ]
        rendered = []
        for i, (line, comment) in enumerate(lines):
            line += "," if i < len(lines) - 1 else ""
            rendered.append(f"{line}  -- {comment}" if comment else line)
        blocks.append(f"CREATE TABLE {table.name} (\n" + "\n".join(rendered) + "\n);")
    return "\n\n".join(blocks)


def _table_rows(table: Table, rng: random.Random, ids: dict[str, list[int]]) -> list[dict[str, Any]]:
    eligible = {}
    for column in table.fks():
        parents = ids[column.references]
        eligible[column.name] = rng.sample(parents, max(1, round(len(parents) * FK_PARENT_SHARE)))
    names_seen: set[str] = set()
    rows = []
    for i in range(rng.randint(*table.rows)):
        row: dict[str, Any] = {}
        for column in table.columns:
            if column.role == "pk":
                row[column.name] = i + 1
            elif column.role == "fk":
                row[column.name] = rng.choice(eligible[column.name])
            elif column.role == "name":
                value = column.gen(rng, row)
                for _ in range(NAME_RETRIES):
                    if value not in names_seen:
                        break
                    value = column.gen(rng, row)
                else:
                    value = f"{value} {i + 1}"
                names_seen.add(value)
                row[column.name] = value
            else:
                row[column.name] = column.gen(rng, row)
        rows.append(row)
    return rows


def build_database(domain: Domain, seed: int, path: Path) -> None:
    rng = random.Random(f"{domain.name}:{seed}:{GENERATOR_VERSION}")
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.unlink(missing_ok=True)
    with sqlite3.connect(tmp) as conn:
        ids: dict[str, list[int]] = {}
        for table in domain.tables:
            columns = ", ".join(
                f"{c.name} {c.sql_type}{' PRIMARY KEY' if c.role == 'pk' else ''}" for c in table.columns
            )
            conn.execute(f"CREATE TABLE {table.name} ({columns})")
            rows = _table_rows(table, rng, ids)
            names = [c.name for c in table.columns]
            conn.executemany(
                f"INSERT INTO {table.name} VALUES ({', '.join('?' for _ in names)})",
                [tuple(r[n] for n in names) for r in rows],
            )
            ids[table.name] = [r[table.pk.name] for r in rows]
    conn.close()
    os.replace(tmp, path)


def database_path(domain_name: str, seed: int, cache_dir: Path | None = None) -> Path:
    """The path of the (domain, seed) database, built first if the cache lacks it."""
    cache = cache_dir or default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{domain_name}-s{seed}-v{GENERATOR_VERSION}.sqlite"
    if not path.exists():
        build_database(DOMAINS[domain_name], seed, path)
    return path
