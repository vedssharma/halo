"""Question templates. Each one reads a domain's schema and its database, picks values that exist, and returns a
question with its reference query. Every question names its output columns, rounding and ordering, so one result
answers it."""

import random
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass

from text2sql.schema import Column, Domain, Table

MAX_LIST_ROWS = 40


@dataclass(frozen=True)
class Question:
    template: str
    question: str
    sql: str
    ordered: bool  # whether row order is part of the answer

    def to_dict(self) -> dict:
        return asdict(self)


Template = Callable[[random.Random, Domain, sqlite3.Connection], Question | None]
TEMPLATES: dict[str, Template] = {}


def template(fn: Template) -> Template:
    TEMPLATES[fn.__name__] = fn
    return fn


def _value(column: Column, alias: str = "") -> str:
    """The column as a SQL expression, money converted from cents to dollars."""
    ref = f"{alias}.{column.name}" if alias else column.name
    return f"{ref} / 100.0" if column.role == "money" else ref


def _label(column: Column) -> str:
    return f"{column.label} in dollars" if column.role == "money" else column.label


def _a(phrase: str) -> str:
    return f"{'an' if phrase[0].lower() in 'aeiou' else 'a'} {phrase}"


def _measures(table: Table) -> list[Column]:
    return table.by_role("number", "money")


def _rows(conn: sqlite3.Connection, sql: str) -> list[tuple]:
    return conn.execute(sql).fetchall()


def _existing(conn: sqlite3.Connection, table: Table, column: Column) -> list:
    return [
        r[0]
        for r in _rows(
            conn, f"SELECT DISTINCT {column.name} FROM {table.name} WHERE {column.name} IS NOT NULL ORDER BY 1"
        )
    ]


def _years(conn: sqlite3.Connection, table: Table, column: Column) -> list[str]:
    return [
        r[0]
        for r in _rows(
            conn,
            f"SELECT DISTINCT strftime('%Y', {column.name}) FROM {table.name} WHERE {column.name} IS NOT NULL ORDER BY 1",
        )
    ]


def _parent_child_pairs(domain: Domain) -> list[tuple[Table, Table, Column]]:
    """(parent, child, child's fk column) for every parent that has a name column."""
    return [
        (parent, child, fk)
        for parent in domain.tables
        if parent.name_column()
        for child, fk in domain.children(parent.name)
    ]


def _pick(rng: random.Random, options: list):
    return rng.choice(options) if options else None


@template
def count_by_category(rng, domain, conn):
    table = _pick(rng, [t for t in domain.tables if t.by_role("category")])
    if not table:
        return None
    column = rng.choice(table.by_role("category"))
    value = rng.choice(_existing(conn, table, column))
    where = f"{column.name} = '{value}'"
    question = f"How many {table.plural} have {_a(column.label)} of '{value}'"
    flags = table.by_role("flag")
    if flags and rng.random() < 0.5:
        flag = rng.choice(flags)
        where += f" AND {flag.name} = 1"
        question += f" and are {flag.label}"
    return Question("count_by_category", question + "?", f"SELECT COUNT(*) FROM {table.name} WHERE {where}", False)


@template
def aggregate_per_category(rng, domain, conn):
    options = [(t, c) for t in domain.tables for c in t.by_role("category") if _measures(t)]
    if not options:
        return None
    table, group = rng.choice(options)
    measure = rng.choice(_measures(table))
    fn, phrase, result = rng.choice(
        (("AVG", "the average", "average"), ("SUM", "the sum of the", "sum"), ("MAX", "the highest", "maximum"))
    )
    question = (
        f"For each {group.label}, what is {phrase} {_label(measure)} of {table.plural}? Return the {group.label} "
        f"and the {result} rounded to 2 decimal places, ordered by {group.label} alphabetically."
    )
    sql = (
        f"SELECT {group.name}, ROUND({fn}({_value(measure)}), 2) FROM {table.name} "
        f"GROUP BY {group.name} ORDER BY {group.name}"
    )
    return Question("aggregate_per_category", question, sql, True)


@template
def top_parents_by_total(rng, domain, conn):
    options = [(p, c, fk) for p, c, fk in _parent_child_pairs(domain) if c.by_role("money")]
    if not options:
        return None
    parent, child, fk = rng.choice(options)
    money = rng.choice(child.by_role("money"))
    name = parent.name_column()
    k = rng.choice((3, 5))
    where, scope = "", ""
    dates = child.by_role("date")
    if dates and rng.random() < 0.5:
        date = rng.choice(dates)
        year = rng.choice(_years(conn, child, date))
        where, scope = f" WHERE strftime('%Y', c.{date.name}) = '{year}'", f" with {_a(date.label)} in {year}"
    sql = (
        f"SELECT p.{name.name}, ROUND(SUM(c.{money.name}) / 100.0, 2) AS total FROM {parent.name} p "
        f"JOIN {child.name} c ON c.{fk.name} = p.{parent.pk.name}{where} GROUP BY p.{parent.pk.name} "
        f"ORDER BY total DESC, p.{name.name} LIMIT {k}"
    )
    question = (
        f"Which {k} {parent.plural} have the highest total {money.label} in dollars across their "
        f"{child.plural}{scope}? Return each {parent.singular}'s {name.label} and the total rounded to 2 decimal "
        f"places, from highest to lowest total, breaking ties by {name.label} alphabetically."
    )
    return Question("top_parents_by_total", question, sql, True)


@template
def parents_with_many_children(rng, domain, conn):
    parent, child, fk = _pick(rng, _parent_child_pairs(domain)) or (None, None, None)
    if not parent:
        return None
    name = parent.name_column()
    counts = sorted((r[0] for r in _rows(conn, f"SELECT COUNT(*) FROM {child.name} GROUP BY {fk.name}")), reverse=True)
    cutoff = counts[min(len(counts) - 1, rng.randint(3, 15))]
    sql = (
        f"SELECT p.{name.name}, COUNT(*) AS n FROM {parent.name} p JOIN {child.name} c "
        f"ON c.{fk.name} = p.{parent.pk.name} GROUP BY p.{parent.pk.name} HAVING COUNT(*) >= {cutoff} "
        f"ORDER BY n DESC, p.{name.name}"
    )
    question = (
        f"Which {parent.plural} have at least {cutoff} {child.plural}? Return the {name.label} and the number of "
        f"{child.plural}, ordered by that number from highest to lowest, then by {name.label} alphabetically."
    )
    return Question("parents_with_many_children", question, sql, True)


@template
def parents_without_children(rng, domain, conn):
    parent, child, fk = _pick(rng, _parent_child_pairs(domain)) or (None, None, None)
    if not parent:
        return None
    missing = f"NOT EXISTS (SELECT 1 FROM {child.name} c WHERE c.{fk.name} = p.{parent.pk.name})"
    if rng.random() < 0.5:
        sql = f"SELECT COUNT(*) FROM {parent.name} p WHERE {missing}"
        return Question(
            "parents_without_children", f"How many {parent.plural} have no {child.plural} at all?", sql, False
        )
    name = parent.name_column()
    sql = f"SELECT p.{name.name} FROM {parent.name} p WHERE {missing} ORDER BY p.{name.name}"
    question = f"List the {name.label} of every {parent.singular} that has no {child.plural}, in alphabetical order."
    return Question("parents_without_children", question, sql, True)


@template
def above_average(rng, domain, conn):
    table = _pick(rng, [t for t in domain.tables if t.name_column() and _measures(t)])
    if not table:
        return None
    measure, name = rng.choice(_measures(table)), table.name_column()
    where = f"{measure.name} > (SELECT AVG({measure.name}) FROM {table.name})"
    average = f"the average {measure.label} of all {table.plural}"
    if _rows(conn, f"SELECT COUNT(*) FROM {table.name} WHERE {where}")[0][0] > MAX_LIST_ROWS:
        question = f"How many {table.plural} have {_a(measure.label)} above {average}?"
        return Question("above_average", question, f"SELECT COUNT(*) FROM {table.name} WHERE {where}", False)
    sql = f"SELECT {name.name} FROM {table.name} WHERE {where} ORDER BY {name.name}"
    question = f"List the {name.label} of every {table.singular} whose {measure.label} is above {average}, in alphabetical order."
    return Question("above_average", question, sql, True)


@template
def missing_values(rng, domain, conn):
    options = [(t, c) for t in domain.tables for c in t.columns if c.nulls]
    if not options:
        return None
    table, column = rng.choice(options)
    if rng.random() < 0.5:
        sql = f"SELECT COUNT(*) FROM {table.name} WHERE {column.name} IS NULL"
        return Question("missing_values", f"How many {table.plural} have no {column.label} recorded?", sql, False)
    sql = f"SELECT ROUND(100.0 * COUNT({column.name}) / COUNT(*), 2) FROM {table.name}"
    question = f"What percentage of {table.plural} have {_a(column.label)} recorded? Round to 2 decimal places."
    return Question("missing_values", question, sql, False)


@template
def flag_percentage(rng, domain, conn):
    table = _pick(rng, [t for t in domain.tables if t.by_role("flag")])
    if not table:
        return None
    flag = rng.choice(table.by_role("flag"))
    groups = table.by_role("category")
    if groups and rng.random() < 0.6:
        group = rng.choice(groups)
        sql = (
            f"SELECT {group.name}, ROUND(100.0 * SUM({flag.name}) / COUNT(*), 2) FROM {table.name} "
            f"GROUP BY {group.name} ORDER BY {group.name}"
        )
        question = (
            f"For each {group.label}, what percentage of {table.plural} are {flag.label}? Return the {group.label} and "
            f"the percentage rounded to 2 decimal places, ordered by {group.label} alphabetically."
        )
        return Question("flag_percentage", question, sql, True)
    sql = f"SELECT ROUND(100.0 * SUM({flag.name}) / COUNT(*), 2) FROM {table.name}"
    return Question(
        "flag_percentage",
        f"What percentage of {table.plural} are {flag.label}? Round to 2 decimal places.",
        sql,
        False,
    )


@template
def monthly_breakdown(rng, domain, conn):
    table = _pick(rng, [t for t in domain.tables if t.by_role("date") and t.fks()])
    if not table:
        return None
    date = rng.choice(table.by_role("date"))
    year = rng.choice(_years(conn, table, date))
    month = f"strftime('%Y-%m', {date.name})"
    where = f"WHERE strftime('%Y', {date.name}) = '{year}'"
    money = table.by_role("money")
    if money and rng.random() < 0.6:
        measure = rng.choice(money)
        select, what = (
            f"ROUND(SUM({measure.name}) / 100.0, 2)",
            f"the total {measure.label} in dollars rounded to 2 decimal places",
        )
    else:
        select, what = "COUNT(*)", f"the number of {table.plural}"
    sql = f"SELECT {month} AS month, {select} FROM {table.name} {where} GROUP BY month ORDER BY month"
    question = (
        f"Break down {table.plural} by the month of their {date.label} in {year}. For each month that has any, "
        f"return the month as YYYY-MM and {what}, in chronological order."
    )
    return Question("monthly_breakdown", question, sql, True)


@template
def best_in_each_group(rng, domain, conn):
    options = [(t, c) for t in domain.tables if t.name_column() and _measures(t) for c in t.by_role("category")]
    if not options:
        return None
    table, group = rng.choice(options)
    measure, name = rng.choice(_measures(table)), table.name_column()
    direction, word = rng.choice((("DESC", "highest"), ("ASC", "lowest")))
    sql = (
        f"SELECT {group.name}, {name.name}, {_value(measure)} FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY "
        f"{group.name} ORDER BY {measure.name} {direction}, {name.name}) AS rn FROM {table.name} WHERE {measure.name} "
        f"IS NOT NULL) WHERE rn = 1 ORDER BY {group.name}"
    )
    question = (
        f"For each {group.label}, which {table.singular} has the {word} {measure.label}? Return the {group.label}, "
        f"the {table.singular}'s {name.label} and its {_label(measure)}, ordered by {group.label} alphabetically. "
        f"If several are tied, take the one whose {name.label} comes first alphabetically, and ignore "
        f"{table.plural} with no {measure.label}."
    )
    return Question("best_in_each_group", question, sql, True)


@template
def through_two_joins(rng, domain, conn):
    chains = [
        (top, mid, mid_fk, low, low_fk)
        for top, mid, mid_fk in _parent_child_pairs(domain)
        for low, low_fk in domain.children(mid.name)
    ]
    if not chains:
        return None
    top, mid, mid_fk, low, low_fk = rng.choice(chains)
    joins = (
        f"FROM {top.name} t JOIN {mid.name} m ON m.{mid_fk.name} = t.{top.pk.name} "
        f"JOIN {low.name} l ON l.{low_fk.name} = m.{mid.pk.name}"
    )
    money = low.by_role("money")
    groups = top.by_role("category")
    if groups and money and rng.random() < 0.5:
        group, measure = rng.choice(groups), rng.choice(money)
        sql = f"SELECT t.{group.name}, ROUND(SUM(l.{measure.name}) / 100.0, 2) {joins} GROUP BY t.{group.name} ORDER BY t.{group.name}"
        question = (
            f"For each {group.label} of {top.plural}, what is the total {measure.label} in dollars of the "
            f"{low.plural} that belong to their {mid.plural}? Return the {group.label} and the total rounded to 2 "
            f"decimal places, ordered by {group.label} alphabetically."
        )
        return Question("through_two_joins", question, sql, True)
    name = top.name_column()
    k = rng.choice((3, 5))
    sql = f"SELECT t.{name.name}, COUNT(*) AS n {joins} GROUP BY t.{top.pk.name} ORDER BY n DESC, t.{name.name} LIMIT {k}"
    question = (
        f"Which {k} {top.plural} have the most {low.plural}, counting the {low.plural} of "
        f"all their {mid.plural}? Return the {name.label} and the count, highest first, breaking ties by "
        f"{name.label} alphabetically."
    )
    return Question("through_two_joins", question, sql, True)


@template
def distinct_parents(rng, domain, conn):
    options = [(p, c, fk) for p, c, fk in _parent_child_pairs(domain) if c.by_role("category")]
    if not options:
        return None
    parent, child, fk = rng.choice(options)
    column = rng.choice(child.by_role("category"))
    value = rng.choice(_existing(conn, child, column))
    sql = f"SELECT COUNT(DISTINCT {fk.name}) FROM {child.name} WHERE {column.name} = '{value}'"
    question = (
        f"How many different {parent.plural} have at least one {child.singular} with {_a(column.label)} of '{value}'?"
    )
    return Question("distinct_parents", question, sql, False)


@template
def counts_including_zero(rng, domain, conn):
    parent, child, fk = _pick(rng, _parent_child_pairs(domain)) or (None, None, None)
    if not parent:
        return None
    name = parent.name_column()
    sql = (
        f"SELECT p.{name.name}, COUNT(c.{child.pk.name}) AS n FROM {parent.name} p LEFT JOIN {child.name} c "
        f"ON c.{fk.name} = p.{parent.pk.name} GROUP BY p.{parent.pk.name} ORDER BY n, p.{name.name} LIMIT 10"
    )
    question = (
        f"List {parent.plural} with their number of {child.plural}, including {parent.plural} that have none. "
        f"Return the {name.label} and the count, ordered by the count from lowest to highest and then by "
        f"{name.label} alphabetically, and return only the first 10 rows."
    )
    return Question("counts_including_zero", question, sql, True)


@template
def children_per_parent(rng, domain, conn):
    parent, child, fk = _pick(rng, _parent_child_pairs(domain)) or (None, None, None)
    if not parent:
        return None
    sql = f"SELECT ROUND(1.0 * (SELECT COUNT(*) FROM {child.name}) / (SELECT COUNT(*) FROM {parent.name}), 2)"
    question = (
        f"On average, how many {child.plural} are there per {parent.singular}, counting {parent.plural} that have "
        f"none? Round to 2 decimal places."
    )
    return Question("children_per_parent", question, sql, False)


@template
def busiest_category_in_year(rng, domain, conn):
    options = [(t, c, d) for t in domain.tables for c in t.by_role("category") for d in t.by_role("date")]
    if not options:
        return None
    table, group, date = rng.choice(options)
    year = rng.choice(_years(conn, table, date))
    sql = (
        f"SELECT {group.name}, COUNT(*) AS n FROM {table.name} WHERE strftime('%Y', {date.name}) = '{year}' "
        f"GROUP BY {group.name} ORDER BY n DESC LIMIT 1"
    )
    top = _rows(conn, sql.replace(" LIMIT 1", " LIMIT 2"))
    if top[0][1] < 3 or (len(top) == 2 and top[0][1] == top[1][1]):
        return None  # too few rows to be a real question, or a tie for first with no single answer
    question = (
        f"Among {table.plural} with {_a(date.label)} in {year}, which {group.label} is the most common? Return the "
        f"{group.label} and how many {table.plural} have it."
    )
    return Question("busiest_category_in_year", question, sql, False)


def generate_questions(
    domain: Domain, conn: sqlite3.Connection, rng: random.Random, count: int, max_attempts: int = 200
) -> list[Question]:
    """Up to `count` distinct questions whose reference query runs and returns a usable answer."""
    questions: dict[str, Question] = {}
    names = sorted(TEMPLATES)
    for _ in range(max_attempts):
        if len(questions) >= count:
            break
        question = TEMPLATES[rng.choice(names)](rng, domain, conn)
        if question is None or question.sql in questions:
            continue
        rows = _rows(conn, question.sql)
        if not rows or len(rows) > MAX_LIST_ROWS or all(v is None for row in rows for v in row):
            continue
        questions[question.sql] = question
    return list(questions.values())
