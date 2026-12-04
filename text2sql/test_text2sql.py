"""Tests for the generator, the reward and the eval. Run: python -m pytest text2sql"""

import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from text2sql import eval as text2sql_eval
from text2sql.dataset import build_split, db_path_of
from text2sql.dbgen import build_database, database_path
from text2sql.domains import EVAL_DOMAINS, RETAIL, TRAIN_DOMAINS
from text2sql.prepare_training import prepare
from text2sql.questions import TEMPLATES, hard_templates
from text2sql.reward import extract_sql, results_match, score


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TEXT2SQL_CACHE", str(tmp_path / "dbs"))


def fenced(sql: str) -> str:
    return f"Here it is:\n```sql\n{sql}\n```"


def test_train_and_eval_domains_are_disjoint():
    assert not {d.name for d in TRAIN_DOMAINS} & {d.name for d in EVAL_DOMAINS}


def test_same_seed_builds_the_same_database(tmp_path):
    a, b = tmp_path / "a.sqlite", tmp_path / "b.sqlite"
    build_database(RETAIL, 7, a)
    build_database(RETAIL, 7, b)
    dump = lambda p: list(sqlite3.connect(p).iterdump())  # noqa: E731
    assert dump(a) == dump(b)


def test_every_template_is_used_and_every_reference_scores_one():
    rows = build_split("train", 48, 12, 0) + build_split("eval", 16, 12, 1_000_000)
    assert {r["template"] for r in rows} == set(TEMPLATES)
    for row in rows:
        verdict = score(db_path_of(row), row["sql"], row["ordered"], fenced(row["sql"]))
        assert verdict.status == "match", row


def test_eval_questions_are_rebuilt_identically():
    assert build_split("eval", 4, 5, 1_000_000) == build_split("eval", 4, 5, 1_000_000)


def test_hard_only_split_uses_only_hard_templates():
    rows = build_split("train", 16, 8, 0, templates=hard_templates())
    assert {r["template"] for r in rows} == hard_templates()
    assert build_split("eval", 4, 5, 1_000_000, templates=None) == build_split("eval", 4, 5, 1_000_000)


def test_new_seeds_give_new_questions():
    old = {r["question"] for r in build_split("eval", 8, 10, 1_000_000)}
    new = {r["question"] for r in build_split("eval", 8, 10, 2_000_000)}
    assert len(new - old) > len(new) // 2


@pytest.fixture
def retail_db() -> Path:
    return database_path("retail", 3)


def test_column_order_and_number_types_do_not_matter():
    assert results_match([("a", 3)], [(3.0, "a")], ordered=False)
    assert results_match([(1.236,)], [(1.23,)], ordered=False) is False
    assert results_match([("x", 6304.4)], [("x", "6304.40")], ordered=False)  # printf('%.2f', ...) gives text
    assert not results_match([("6304.40",)], [("6304.41",)], ordered=False)
    assert results_match([(1.23,)], [(1.2300000001,)], ordered=False)


def test_row_order_counts_only_when_ordered():
    assert results_match([(1,), (2,)], [(2,), (1,)], ordered=False)
    assert not results_match([(1,), (2,)], [(2,), (1,)], ordered=True)


def test_extra_column_is_wrong():
    assert not results_match([("a",)], [("a", 1)], ordered=False)


def test_integer_division_is_wrong(retail_db):
    reference = "SELECT ROUND(100.0 * SUM(is_active) / COUNT(*), 2) FROM customers"
    wrong = "SELECT ROUND(100 * SUM(is_active) / COUNT(*) / 100.0 * 100, 2) FROM customers"
    assert score(retail_db, reference, False, fenced(reference)).reward == 1.0
    assert score(retail_db, reference, False, fenced("SELECT SUM(is_active) / COUNT(*) FROM customers")).reward == 0.0
    assert score(retail_db, reference, False, fenced(wrong)).reward == 0.0


def test_count_star_on_left_join_is_wrong(retail_db):
    reference = (
        "SELECT p.full_name, COUNT(c.order_id) AS n FROM customers p LEFT JOIN orders c ON c.customer_id = "
        "p.customer_id GROUP BY p.customer_id ORDER BY n, p.full_name LIMIT 10"
    )
    wrong = reference.replace("COUNT(c.order_id)", "COUNT(*)")
    assert score(retail_db, reference, True, fenced(wrong)).reward == 0.0


def test_equivalent_query_matches(retail_db):
    reference = "SELECT COUNT(*) FROM customers p WHERE NOT EXISTS (SELECT 1 FROM orders c WHERE c.customer_id = p.customer_id)"
    other = "SELECT COUNT(*) FROM customers WHERE customer_id NOT IN (SELECT customer_id FROM orders)"
    assert score(retail_db, reference, False, fenced(other)).status == "match"


def test_writes_attach_and_runaway_queries_are_refused(retail_db, tmp_path):
    reference = "SELECT COUNT(*) FROM customers"
    assert score(retail_db, reference, False, fenced("SELECT 1; DELETE FROM customers")).status == "error"
    attach = f"WITH x AS (SELECT 1) SELECT * FROM x; ATTACH DATABASE '{tmp_path / 'x.db'}' AS x"
    assert score(retail_db, reference, False, fenced(attach)).status == "error"
    forever = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT COUNT(*) FROM r"
    assert score(retail_db, reference, False, fenced(forever)).status == "timeout"
    assert sqlite3.connect(retail_db).execute(reference).fetchone()[0] > 0


def test_extract_sql():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("first ```sql\nSELECT 1\n``` then ```sql\nSELECT 2\n```") == "SELECT 2"
    assert extract_sql("```\nselect 3\n```") == "select 3"
    assert extract_sql("SELECT 4") == "SELECT 4"
    assert extract_sql("```sql\n/* why */\n-- how\nSELECT 5\n```") == "/* why */\n-- how\nSELECT 5"
    assert extract_sql("```sql\n/* SELECT */ DELETE FROM customers\n```") is None
    assert extract_sql("I cannot answer that.") is None
    assert extract_sql("```sql\nDROP TABLE customers\n```") is None
    assert extract_sql(None) is None


class _FakeModel(BaseHTTPRequestHandler):
    """Answers each question with its reference query, or with nonsense when `wrong` is set."""

    answers: dict[str, str] = {}
    wrong = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][-1]["content"]
        sql = "SELECT 'nope'" if self.wrong else self.answers[prompt]
        reply = {
            "choices": [{"message": {"content": fenced(sql), "reasoning": "think"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 5},
        }
        payload = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.mark.parametrize(("wrong", "expected"), [(False, 100.0), (True, 0.0)])
def test_eval_end_to_end(tmp_path, monkeypatch, wrong, expected):
    rows = build_split("eval", 4, 5, 1_000_000)
    _FakeModel.answers = {r["prompt"][-1]["content"]: r["sql"] for r in rows}
    _FakeModel.wrong = wrong
    server = HTTPServer(("127.0.0.1", 0), _FakeModel)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    out = tmp_path / "result.json"
    argv = [
        "eval",
        "--dbs",
        "4",
        "--per-db",
        "5",
        "--seeds",
        "0",
        "1",
        "--out",
        str(out),
        "--base-url",
        f"http://127.0.0.1:{server.server_port}/v1",
        "--model",
        "fake",
        "--concurrency",
        "4",
    ]
    monkeypatch.setattr("sys.argv", argv)
    text2sql_eval.main()
    server.shutdown()
    summary = json.loads(out.read_text())
    assert summary["accuracy"] == expected
    assert summary["accuracy_hard"] == expected
    assert summary["questions"] == len(rows)


def test_prepare_training_keeps_only_groups_with_something_to_teach():
    def group(*pairs):
        return {
            "prompt": [{"role": "user", "content": "q"}],
            "completions": [[{"role": "assistant", "content": c, "thinking": "t"}] for c, _ in pairs],
            "rewards": [r for _, r in pairs],
        }

    row = prepare(group(("a", 1.0), ("b", 0.0), ("c<|message|>", 0.0)), "low")
    assert row["rewards"] == [1.0, 0.0] and row["reasoning_effort"] == "low"
    assert set(row) == {"prompt", "completions", "rewards", "reasoning_effort"}
    assert prepare(group(("a", 1.0), ("b", 1.0)), "low") is None  # all right
    assert prepare(group(("a", 1.0), ("<|start|>b", 0.0)), "low") is None  # only one clean completion left
