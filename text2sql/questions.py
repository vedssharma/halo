"""Question templates. Each one reads a domain's schema and its database, picks values that exist, and returns a
question with its reference query. Every question names its output columns, rounding and ordering, so one result
answers it."""

import random
import sqlite3
from collections.abc import Callable, Collection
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
WEIGHTS: dict[str, float] = {}
HARD_WEIGHT = 3.0  # multi-step analytics questions, where the base model fails, drawn 3x as often as basic ones


def template(fn: Template | None = None, *, weight: float = 1.0):
    """Registers a template; `weight` sets how often generate_questions draws it."""

    def register(fn: Template) -> Template:
        TEMPLATES[fn.__name__] = fn
        WEIGHTS[fn.__name__] = weight
        return fn

    return register(fn) if fn else register


def _value(column: Column, alias: str = "") -> str:
    """The column as a SQL expression, money converted from cents to dollars."""
    ref = f"{alias}.{column.name}" if alias else column.name
    return f"{ref} / 100.0" if column.role == "money" else ref


def _label(column: Column) -> str:
    return f"{column.label} in dollars" if column.role == "money" else column.label


def _total(column: Column) -> str:
    """'total fee', but not 'total total charge'."""
    return f"sum of the {column.label}" if "total" in column.label else f"total {column.label}"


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
        f"Which {k} {parent.plural} have the highest {_total(money)} in dollars across their "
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
            f"the {_total(measure)} in dollars rounded to 2 decimal places",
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
            f"For each {group.label} of {top.plural}, what is the {_total(measure)} in dollars of the "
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


# --- Multi-step analytics questions ---------------------------------------------------------------------------------


def _fact_tables(domain: Domain) -> list[Table]:
    """Tables that record events: they reference another table and carry a date."""
    return [t for t in domain.tables if t.fks() and t.by_role("date")]


def _monthly_totals(table: Table, date: Column, year: str, money: Column | None) -> str:
    total = f"SUM({money.name})" if money else "COUNT(*)"
    return (
        f"WITH m AS (SELECT strftime('%Y-%m', {date.name}) AS month, {total} AS total FROM {table.name} "
        f"WHERE strftime('%Y', {date.name}) = '{year}' GROUP BY month)"
    )


def _monthly_what(table: Table, money: Column | None) -> tuple[str, str]:
    """(what is totalled, how to scale it) for a monthly series."""
    if money:
        return f"the {_total(money)} in dollars", " / 100.0"
    return f"the number of {table.plural}", ""


@template(weight=HARD_WEIGHT)
def top_n_per_group(rng, domain, conn):
    options = [(t, c) for t in domain.tables if t.name_column() and _measures(t) for c in t.by_role("category")]
    if not options:
        return None
    table, group = rng.choice(options)
    measure, name, k = rng.choice(_measures(table)), table.name_column(), rng.choice((2, 3))
    value = f"ROUND({measure.name} / 100.0, 2)" if measure.role == "money" else measure.name
    sql = (
        f"SELECT {group.name}, {name.name}, {value} FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY {group.name} "
        f"ORDER BY {measure.name} DESC, {name.name}) AS rn FROM {table.name} WHERE {measure.name} IS NOT NULL) "
        f"WHERE rn <= {k} ORDER BY {group.name}, rn"
    )
    question = (
        f"For each {group.label}, list the {k} {table.plural} with the highest {measure.label}. Return the "
        f"{group.label}, the {name.label} and the {_label(measure)}"
        f"{' rounded to 2 decimal places' if measure.role == 'money' else ''}, ordered by {group.label} "
        f"alphabetically and then from highest to lowest {measure.label}, breaking ties by {name.label} "
        f"alphabetically. Skip {table.plural} with no {measure.label}."
    )
    return Question("top_n_per_group", question, sql, True)


@template(weight=HARD_WEIGHT)
def month_over_month(rng, domain, conn):
    table = _pick(rng, _fact_tables(domain))
    if not table:
        return None
    date = rng.choice(table.by_role("date"))
    year = rng.choice(_years(conn, table, date))
    money = _pick(rng, table.by_role("money")) if rng.random() < 0.6 else None
    what, scale = _monthly_what(table, money)
    sql = (
        f"{_monthly_totals(table, date, year, money)} SELECT month, ROUND(total{scale}, 2), "
        f"ROUND((total - LAG(total) OVER (ORDER BY month)){scale}, 2) FROM m ORDER BY month"
    )
    question = (
        f"Using the {date.label} of {table.plural}, compute {what} for each month of {year} that has any, and the "
        f"change from the previous such month. Return the month as YYYY-MM, the monthly figure and the change, both "
        f"rounded to 2 decimal places, in chronological order. The first month's change is NULL."
    )
    return Question("month_over_month", question, sql, True)


@template(weight=HARD_WEIGHT)
def running_total(rng, domain, conn):
    table = _pick(rng, _fact_tables(domain))
    if not table:
        return None
    date = rng.choice(table.by_role("date"))
    year = rng.choice(_years(conn, table, date))
    money = _pick(rng, table.by_role("money")) if rng.random() < 0.6 else None
    what, scale = _monthly_what(table, money)
    sql = (
        f"{_monthly_totals(table, date, year, money)} SELECT month, ROUND(SUM(total) OVER (ORDER BY month){scale}, 2) "
        f"FROM m ORDER BY month"
    )
    question = (
        f"Give a running total of {what} over {year}, by the month of their {date.label}: for each month of {year} "
        f"that has any, the cumulative figure from the start of {year} through the end of that month. Return the "
        f"month as YYYY-MM and the cumulative figure rounded to 2 decimal places, in chronological order."
    )
    return Question("running_total", question, sql, True)


@template(weight=HARD_WEIGHT)
def all_children_match(rng, domain, conn):
    options = [(p, c, fk) for p, c, fk in _parent_child_pairs(domain) if c.by_role("category")]
    if not options:
        return None
    parent, child, fk = rng.choice(options)
    column, name = rng.choice(child.by_role("category")), parent.name_column()
    value = rng.choice(_existing(conn, child, column))
    grouped = (
        f"FROM {parent.name} p JOIN {child.name} c ON c.{fk.name} = p.{parent.pk.name} GROUP BY p.{parent.pk.name} "
        f"HAVING SUM(c.{column.name} <> '{value}') = 0"
    )
    condition = (
        f"{parent.plural} that have at least one {child.singular}, where every one of their {child.plural} has "
        f"{_a(column.label)} of '{value}'"
    )
    if _rows(conn, f"SELECT COUNT(*) FROM (SELECT 1 {grouped})")[0][0] > MAX_LIST_ROWS:
        return Question(
            "all_children_match", f"How many {condition}?", f"SELECT COUNT(*) FROM (SELECT 1 {grouped})", False
        )
    sql = f"SELECT p.{name.name} {grouped} ORDER BY p.{name.name}"
    question = f"List the {name.label} of all {condition}, in alphabetical order."
    return Question("all_children_match", question, sql, True)


@template(weight=HARD_WEIGHT)
def active_in_two_years(rng, domain, conn):
    options = [(p, c, fk) for p, c, fk in _parent_child_pairs(domain) if c.by_role("date")]
    if not options:
        return None
    parent, child, fk = rng.choice(options)
    date = rng.choice(child.by_role("date"))
    years = _years(conn, child, date)
    if len(years) < 2:
        return None
    first, second = sorted(rng.sample(years, 2))
    exists = (
        f"EXISTS (SELECT 1 FROM {child.name} c WHERE c.{fk.name} = p.{parent.pk.name} "
        f"AND strftime('%Y', c.{date.name}) = '{{}}')"
    )
    if rng.random() < 0.5:
        where, phrase = f"{exists.format(first)} AND {exists.format(second)}", f"in both {first} and {second}"
    else:
        where, phrase = f"{exists.format(first)} AND NOT {exists.format(second)}", f"in {first} but none in {second}"
    sql = f"SELECT COUNT(*) FROM {parent.name} p WHERE {where}"
    question = f"How many {parent.plural} have {child.plural} with {_a(date.label)} {phrase}?"
    return Question("active_in_two_years", question, sql, False)


@template(weight=HARD_WEIGHT)
def longest_span(rng, domain, conn):
    options = [(p, c, fk) for p, c, fk in _parent_child_pairs(domain) if c.by_role("date")]
    if not options:
        return None
    parent, child, fk = rng.choice(options)
    date, name = rng.choice(child.by_role("date")), parent.name_column()
    sql = (
        f"SELECT p.{name.name}, julianday(MAX(c.{date.name})) - julianday(MIN(c.{date.name})) AS span "
        f"FROM {parent.name} p JOIN {child.name} c ON c.{fk.name} = p.{parent.pk.name} "
        f"WHERE c.{date.name} IS NOT NULL GROUP BY p.{parent.pk.name} HAVING COUNT(c.{date.name}) >= 2 "
        f"ORDER BY span DESC, p.{name.name} LIMIT 5"
    )
    question = (
        f"Among {parent.plural} with at least two {child.plural} that have {_a(date.label)}, which 5 have the "
        f"longest time between the earliest and the latest {date.label} of their {child.plural}? Return the "
        f"{name.label} and that time in days, longest first, breaking ties by {name.label} alphabetically."
    )
    return Question("longest_span", question, sql, True)


@template(weight=HARD_WEIGHT)
def share_of_total(rng, domain, conn):
    options = [(t, c, m) for t in domain.tables for c in t.by_role("category") for m in t.by_role("money")]
    if not options:
        return None
    table, group, money = rng.choice(options)
    sql = (
        f"SELECT {group.name}, ROUND(100.0 * SUM({money.name}) / (SELECT SUM({money.name}) FROM {table.name}), 2) "
        f"AS share FROM {table.name} GROUP BY {group.name} ORDER BY share DESC, {group.name}"
    )
    question = (
        f"What share of the overall {_total(money)} of all {table.plural} comes from each {group.label}? Return the "
        f"{group.label} and its percentage of the overall total rounded to 2 decimal places, from the largest share "
        f"to the smallest, breaking ties by {group.label} alphabetically."
    )
    return Question("share_of_total", question, sql, True)


@template(weight=HARD_WEIGHT)
def above_group_average(rng, domain, conn):
    options = [(t, c) for t in domain.tables if t.name_column() and _measures(t) for c in t.by_role("category")]
    if not options:
        return None
    table, group = rng.choice(options)
    measure, name = rng.choice(_measures(table)), table.name_column()
    where = (
        f"a.{measure.name} > (SELECT AVG(b.{measure.name}) FROM {table.name} b WHERE b.{group.name} = a.{group.name})"
    )
    condition = (
        f"{table.plural} whose {measure.label} is above the average {measure.label} of {table.plural} with the "
        f"same {group.label}"
    )
    if _rows(conn, f"SELECT COUNT(*) FROM {table.name} a WHERE {where}")[0][0] > MAX_LIST_ROWS:
        sql = f"SELECT COUNT(*) FROM {table.name} a WHERE {where}"
        return Question("above_group_average", f"How many {condition} are there?", sql, False)
    sql = f"SELECT a.{name.name}, a.{group.name} FROM {table.name} a WHERE {where} ORDER BY a.{name.name}"
    question = (
        f"List the {condition}. Return the {name.label} and the {group.label}, ordered by {name.label} alphabetically."
    )
    return Question("above_group_average", question, sql, True)


@template(weight=HARD_WEIGHT)
def second_highest(rng, domain, conn):
    options = [(t, c) for t in domain.tables if _measures(t) for c in t.by_role("category")]
    if not options:
        return None
    table, group = rng.choice(options)
    measure = rng.choice(_measures(table))
    value = rng.choice(_existing(conn, table, group))
    scope = f"FROM {table.name} WHERE {group.name} = '{value}'"
    sql = f"SELECT ROUND((SELECT MAX({_value(measure)}) {scope} AND {measure.name} < (SELECT MAX({measure.name}) {scope})), 2)"
    question = (
        f"Among {table.plural} with {_a(group.label)} of '{value}', what is the second-highest distinct "
        f"{_label(measure)}? If several share the highest value, give the next lower value. Round to 2 decimal "
        f"places."
    )
    return Question("second_highest", question, sql, False)


@template(weight=HARD_WEIGHT)
def counts_by_year_pivot(rng, domain, conn):
    options = [(t, c, d) for t in domain.tables for c in t.by_role("category") for d in t.by_role("date")]
    if not options:
        return None
    table, group, date = rng.choice(options)
    years = _years(conn, table, date)
    if len(years) < 2:
        return None
    first, second = sorted(rng.sample(years, 2))
    sql = (
        f"SELECT {group.name}, SUM(CASE WHEN strftime('%Y', {date.name}) = '{first}' THEN 1 ELSE 0 END), "
        f"SUM(CASE WHEN strftime('%Y', {date.name}) = '{second}' THEN 1 ELSE 0 END) FROM {table.name} GROUP BY {group.name} ORDER BY {group.name}"
    )
    question = (
        f"For each {group.label} that appears among {table.plural}, how many {table.plural} have {_a(date.label)} in "
        f"{first}, and how many in {second}? Return the {group.label}, the {first} count and the {second} count as "
        f"three columns, ordered by {group.label} alphabetically, and show 0 where there are none."
    )
    return Question("counts_by_year_pivot", question, sql, True)


@template(weight=HARD_WEIGHT)
def filtered_join_total(rng, domain, conn):
    options = [
        (p, c, fk)
        for p in domain.tables
        for c, fk in domain.children(p.name)
        if c.by_role("money") and p.by_role("category", "flag")
    ]
    if not options:
        return None
    parent, child, fk = rng.choice(options)
    money = rng.choice(child.by_role("money"))
    where, phrases = [], []
    parent_column = rng.choice(parent.by_role("category", "flag"))
    if parent_column.role == "flag":
        where.append(f"p.{parent_column.name} = 1")
        phrases.append(f"that belong to {parent.plural} that are {parent_column.label}")
    else:
        value = rng.choice(_existing(conn, parent, parent_column))
        where.append(f"p.{parent_column.name} = '{value}'")
        phrases.append(f"that belong to {parent.plural} with {_a(parent_column.label)} of '{value}'")
    if child.by_role("category") and rng.random() < 0.7:
        column = rng.choice(child.by_role("category"))
        value = rng.choice(_existing(conn, child, column))
        where.append(f"c.{column.name} = '{value}'")
        phrases.append(f"have {_a(column.label)} of '{value}'")
    if child.by_role("date") and rng.random() < 0.7:
        date = rng.choice(child.by_role("date"))
        year = rng.choice(_years(conn, child, date))
        where.append(f"strftime('%Y', c.{date.name}) = '{year}'")
        phrases.append(f"have {_a(date.label)} in {year}")
    sql = (
        f"SELECT ROUND(SUM(c.{money.name}) / 100.0, 2) FROM {child.name} c JOIN {parent.name} p "
        f"ON c.{fk.name} = p.{parent.pk.name} WHERE {' AND '.join(where)}"
    )
    question = (
        f"What is the {_total(money)} in dollars of {child.plural} {', '.join(phrases[:-1])}"
        f"{' and ' if len(phrases) > 1 else ''}{phrases[-1]}? Round to 2 decimal places."
    )
    return Question("filtered_join_total", question, sql, False)


@template(weight=HARD_WEIGHT)
def first_activity_cohorts(rng, domain, conn):
    options = [(p, c, fk) for p, c, fk in _parent_child_pairs(domain) if c.by_role("date")]
    if not options:
        return None
    parent, child, fk = rng.choice(options)
    date = rng.choice(child.by_role("date"))
    sql = (
        f"SELECT strftime('%Y', first) AS year, COUNT(*) FROM (SELECT MIN({date.name}) AS first FROM {child.name} "
        f"WHERE {date.name} IS NOT NULL GROUP BY {fk.name}) GROUP BY year ORDER BY year"
    )
    question = (
        f"Group {parent.plural} by the year of the earliest {date.label} among their {child.plural}. For each year, "
        f"how many {parent.plural} have their earliest {date.label} in that year? Return the year as YYYY and the "
        f"count, in chronological order, leaving out {parent.plural} with no {child.plural}."
    )
    return Question("first_activity_cohorts", question, sql, True)


@template(weight=HARD_WEIGHT)
def share_of_children_per_parent(rng, domain, conn):
    options = [(p, c, fk) for p, c, fk in _parent_child_pairs(domain) if c.by_role("category")]
    if not options:
        return None
    parent, child, fk = rng.choice(options)
    column, name = rng.choice(child.by_role("category")), parent.name_column()
    value = rng.choice(_existing(conn, child, column))
    sql = (
        f"SELECT p.{name.name}, ROUND(100.0 * SUM(c.{column.name} = '{value}') / COUNT(*), 2) AS pct "
        f"FROM {parent.name} p JOIN {child.name} c ON c.{fk.name} = p.{parent.pk.name} GROUP BY p.{parent.pk.name} "
        f"HAVING COUNT(*) >= 3 ORDER BY pct DESC, p.{name.name} LIMIT 5"
    )
    question = (
        f"Among {parent.plural} with at least 3 {child.plural}, which 5 have the highest percentage of "
        f"{child.plural} with {_a(column.label)} of '{value}'? Return the {name.label} and that percentage rounded "
        f"to 2 decimal places, highest first, breaking ties by {name.label} alphabetically."
    )
    return Question("share_of_children_per_parent", question, sql, True)


@template(weight=HARD_WEIGHT)
def average_total_including_zero(rng, domain, conn):
    options = [(p, c, fk) for p, c, fk in _parent_child_pairs(domain) if c.by_role("money")]
    if not options:
        return None
    parent, child, fk = rng.choice(options)
    money = rng.choice(child.by_role("money"))
    sql = (
        f"SELECT ROUND(AVG(COALESCE(t.total, 0)) / 100.0, 2) FROM {parent.name} p LEFT JOIN (SELECT {fk.name}, "
        f"SUM({money.name}) AS total FROM {child.name} GROUP BY {fk.name}) t ON t.{fk.name} = p.{parent.pk.name}"
    )
    question = (
        f"What is the average {_total(money)} in dollars per {parent.singular}, where each {parent.singular}'s "
        f"figure sums its {child.plural} and {parent.plural} with no {child.plural} count as 0? Round to 2 decimal "
        f"places."
    )
    return Question("average_total_including_zero", question, sql, False)


@template(weight=HARD_WEIGHT)
def peak_month(rng, domain, conn):
    table = _pick(rng, _fact_tables(domain))
    if not table:
        return None
    date = rng.choice(table.by_role("date"))
    year = rng.choice(_years(conn, table, date))
    sql = (
        f"SELECT strftime('%Y-%m', {date.name}) AS month, COUNT(*) AS n FROM {table.name} "
        f"WHERE strftime('%Y', {date.name}) = '{year}' GROUP BY month ORDER BY n DESC LIMIT 1"
    )
    top = _rows(conn, sql.replace(" LIMIT 1", " LIMIT 2"))
    if len(top) == 2 and top[0][1] == top[1][1]:
        return None  # a tie for the peak has no single answer
    question = (
        f"In which month of {year} were there the most {table.plural}, by {date.label}? Return the month as YYYY-MM "
        f"and the number of {table.plural} in it."
    )
    return Question("peak_month", question, sql, False)


@template(weight=HARD_WEIGHT)
def year_over_year_change(rng, domain, conn):
    options = [(t, c, d) for t in _fact_tables(domain) for c in t.by_role("category") for d in t.by_role("date")]
    if not options:
        return None
    table, group, date = rng.choice(options)
    years = _years(conn, table, date)
    if len(years) < 2:
        return None
    first = rng.choice(years[:-1])
    second = str(int(first) + 1)
    if second not in years:
        return None
    count = "SUM(CASE WHEN strftime('%Y', {}) = '{}' THEN 1 ELSE 0 END)"
    before, after = count.format(date.name, first), count.format(date.name, second)
    if _rows(conn, f"SELECT MIN(c) FROM (SELECT {before} AS c FROM {table.name} GROUP BY {group.name})")[0][0] == 0:
        return None  # a group with none in the first year has no percentage change
    sql = (
        f"SELECT {group.name}, {before}, {after}, ROUND(100.0 * ({after} - {before}) / {before}, 2) "
        f"FROM {table.name} GROUP BY {group.name} ORDER BY {group.name}"
    )
    question = (
        f"For each {group.label}, compare the number of {table.plural} with {_a(date.label)} in {first} with the "
        f"number in {second}. Return the {group.label}, the {first} count, the {second} count and the percentage "
        f"change from {first} to {second} rounded to 2 decimal places, ordered by {group.label} alphabetically."
    )
    return Question("year_over_year_change", question, sql, True)


@template(weight=HARD_WEIGHT)
def rolling_average(rng, domain, conn):
    table = _pick(rng, _fact_tables(domain))
    if not table:
        return None
    date = rng.choice(table.by_role("date"))
    year = rng.choice(_years(conn, table, date))
    money = _pick(rng, table.by_role("money")) if rng.random() < 0.5 else None
    what, scale = _monthly_what(table, money)
    sql = (
        f"{_monthly_totals(table, date, year, money)} SELECT month, ROUND(AVG(total) OVER (ORDER BY month ROWS "
        f"BETWEEN 2 PRECEDING AND CURRENT ROW){scale}, 2) FROM m ORDER BY month"
    )
    question = (
        f"Compute {what} for each month of {year} that has any, by {date.label}, then a 3-month rolling average: for "
        f"each of those months, the average of its figure and the figures of up to two preceding months in that "
        f"list. Return the month as YYYY-MM and the rolling average rounded to 2 decimal places, in chronological "
        f"order."
    )
    return Question("rolling_average", question, sql, True)


@template(weight=HARD_WEIGHT)
def retention(rng, domain, conn):
    options = [(p, c, fk) for p, c, fk in _parent_child_pairs(domain) if c.by_role("date")]
    if not options:
        return None
    parent, child, fk = rng.choice(options)
    date = rng.choice(child.by_role("date"))
    years = _years(conn, child, date)
    first = rng.choice(years[:-1]) if len(years) > 1 else None
    if not first or str(int(first) + 1) not in years:
        return None
    second = str(int(first) + 1)
    sql = (
        f"SELECT ROUND(100.0 * SUM(EXISTS (SELECT 1 FROM {child.name} b WHERE b.{fk.name} = a.{fk.name} AND "
        f"strftime('%Y', b.{date.name}) = '{second}')) / COUNT(*), 2) FROM (SELECT DISTINCT {fk.name} FROM "
        f"{child.name} WHERE strftime('%Y', {date.name}) = '{first}') a"
    )
    question = (
        f"Of the {parent.plural} that have at least one {child.singular} with {_a(date.label)} in {first}, what "
        f"percentage also have at least one with {_a(date.label)} in {second}? Round to 2 decimal places."
    )
    return Question("retention", question, sql, False)


@template(weight=HARD_WEIGHT)
def median_value(rng, domain, conn):
    options = [(t, c) for t in domain.tables if _measures(t) for c in t.by_role("category")]
    if not options:
        return None
    table, group = rng.choice(options)
    measure = rng.choice(_measures(table))
    value = rng.choice(_existing(conn, table, group))
    scope = f"FROM {table.name} WHERE {group.name} = '{value}' AND {measure.name} IS NOT NULL"
    count = f"(SELECT COUNT(*) {scope})"
    sql = (
        f"SELECT ROUND(AVG({_value(measure)}), 2) FROM (SELECT {measure.name} {scope} ORDER BY {measure.name} "
        f"LIMIT 2 - {count} % 2 OFFSET ({count} - 1) / 2)"
    )
    question = (
        f"What is the median {_label(measure)} of {table.plural} with {_a(group.label)} of '{value}'? Ignore "
        f"{table.plural} with no {measure.label}; with an even number of values, the median is the average of the "
        f"two middle ones. Round to 2 decimal places."
    )
    return Question("median_value", question, sql, False)


def hard_templates() -> frozenset[str]:
    """The multi-step templates, registered with a weight above 1; training uses only these."""
    return frozenset(name for name, weight in WEIGHTS.items() if weight > 1)


def generate_questions(
    domain: Domain,
    conn: sqlite3.Connection,
    rng: random.Random,
    count: int,
    max_attempts: int = 200,
    templates: Collection[str] | None = None,
) -> list[Question]:
    """Up to `count` distinct questions whose reference query runs and returns a usable answer, drawn from
    `templates` (all of them by default)."""
    questions: dict[str, Question] = {}
    names = sorted(TEMPLATES if templates is None else templates)
    weights = [WEIGHTS[n] for n in names]
    for _ in range(max_attempts):
        if len(questions) >= count:
            break
        question = TEMPLATES[rng.choices(names, weights)[0]](rng, domain, conn)
        if question is None or question.sql in questions:
            continue
        rows = _rows(conn, question.sql)
        if not rows or len(rows) > MAX_LIST_ROWS or all(v is None for row in rows for v in row):
            continue
        questions[question.sql] = question
    return list(questions.values())
