"""The execution-match reward: run the model's query read-only and compare its result with the reference query's.

Numbers compare at 2 decimal places, since every question that returns a fraction asks for that rounding; an
integer equals the same float, and a number formatted as text equals the number. Row order counts only when the question asks for an order. Columns may come in any
order, as long as there are exactly as many as the reference returns."""

import itertools
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

QUERY_SECONDS = 3.0
MAX_ROWS = 10_000
MAX_PERMUTED_COLUMNS = 5
_SQL_BLOCK = re.compile(r"```sql\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")  # a number formatted as text, e.g. printf('%.2f', x)
_ANY_BLOCK = re.compile(r"```[a-zA-Z]*\s*\n?(.*?)```", re.DOTALL)
_QUERY_START = re.compile(r"(?is)^(\s*(--[^\n]*(\n|$)|/\*.*?\*/))*\s*(select|with)\b")  # after any comments

Status = Literal["match", "mismatch", "error", "timeout", "no_sql"]


@dataclass(frozen=True)
class Verdict:
    reward: float
    status: Status
    sql: str | None
    detail: str = ""


def extract_sql(text: str | None) -> str | None:
    """The last ```sql block of the reply, else its last fenced block, else the reply itself if it is a query."""
    if not text:
        return None
    blocks = _SQL_BLOCK.findall(text) or _ANY_BLOCK.findall(text)
    candidate = blocks[-1] if blocks else text
    candidate = candidate.strip().rstrip(";").strip()
    if not _QUERY_START.match(candidate):
        return None
    return candidate


def _deny_attach(action: int, *args) -> int:
    return sqlite3.SQLITE_DENY if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH) else sqlite3.SQLITE_OK


def execute(db_path: Path, sql: str, seconds: float = QUERY_SECONDS) -> list[tuple]:
    """Run one query on a read-only connection. Raises sqlite3.Error on a bad query, TimeoutError past `seconds`,
    and ValueError past MAX_ROWS rows."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    deadline = time.monotonic() + seconds
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    conn.set_authorizer(_deny_attach)
    try:
        rows = conn.execute(sql).fetchmany(MAX_ROWS + 1)
    except sqlite3.OperationalError as error:
        if "interrupted" in str(error):
            raise TimeoutError(f"query ran past {seconds} s") from error
        raise
    finally:
        conn.close()
    if len(rows) > MAX_ROWS:
        raise ValueError(f"query returned more than {MAX_ROWS} rows")
    return rows


def _normalize(value):
    if isinstance(value, str):
        value = value.strip()
        if not _NUMBER.match(value):
            return value
        value = float(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        rounded = round(float(value), 2)
        return 0.0 if rounded == 0 else rounded
    return value


def _sort_key(row: tuple) -> tuple:
    return tuple((type(v).__name__, "" if v is None else v) for v in row)


def _same(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    if not ordered:
        gold, pred = sorted(gold, key=_sort_key), sorted(pred, key=_sort_key)
    return gold == pred


def results_match(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    gold = [tuple(_normalize(v) for v in row) for row in gold]
    pred = [tuple(_normalize(v) for v in row) for row in pred]
    if len(gold) != len(pred):
        return False
    if not gold:
        return True
    width = len(gold[0])
    if any(len(row) != width for row in pred):
        return False
    if _same(gold, pred, ordered):
        return True
    if width > MAX_PERMUTED_COLUMNS:
        return False
    return any(
        _same(gold, [tuple(row[i] for i in order) for row in pred], ordered)
        for order in itertools.permutations(range(width))
        if order != tuple(range(width))
    )


def score(db_path: Path, reference_sql: str, ordered: bool, reply: str | None) -> Verdict:
    sql = extract_sql(reply)
    if sql is None:
        return Verdict(0.0, "no_sql", None)
    try:
        predicted = execute(db_path, sql)
    except TimeoutError as error:
        return Verdict(0.0, "timeout", sql, str(error))
    except (sqlite3.Error, ValueError) as error:
        return Verdict(0.0, "error", sql, str(error))
    gold = execute(db_path, reference_sql)
    if results_match(gold, predicted, ordered):
        return Verdict(1.0, "match", sql)
    return Verdict(0.0, "mismatch", sql)
