"""Schema description types and the value generators that fill a table with synthetic rows."""

import datetime as dt
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["pk", "fk", "name", "category", "number", "money", "date", "flag", "text"]
Gen = Callable[[random.Random, dict[str, Any]], Any]

FIRST_NAMES = [
    "Ava",
    "Liam",
    "Noah",
    "Emma",
    "Olivia",
    "Mason",
    "Sofia",
    "Lucas",
    "Mia",
    "Ethan",
    "Amara",
    "Kenji",
    "Priya",
    "Mateo",
    "Zara",
    "Omar",
    "Lena",
    "Diego",
    "Hana",
    "Ivan",
    "Chloe",
    "Ravi",
    "Nora",
    "Felix",
    "Aisha",
    "Jonas",
    "Elena",
    "Tariq",
    "Mei",
    "Samuel",
    "Leila",
    "Victor",
    "Ines",
    "Arjun",
    "Clara",
    "Hugo",
    "Yara",
    "Daniel",
    "Freya",
    "Malik",
    "Rosa",
    "Theo",
    "Anya",
    "Kofi",
    "Julia",
    "Marco",
    "Selin",
    "Owen",
    "Naomi",
    "Pablo",
]
LAST_NAMES = [
    "Smith",
    "Garcia",
    "Chen",
    "Patel",
    "Kim",
    "Nguyen",
    "Okafor",
    "Muller",
    "Rossi",
    "Silva",
    "Novak",
    "Haddad",
    "Tanaka",
    "Johansson",
    "Kowalski",
    "Ibrahim",
    "Lopez",
    "Fischer",
    "Moreau",
    "Petrov",
    "Shah",
    "Costa",
    "Andersen",
    "Yamamoto",
    "Mensah",
    "Bauer",
    "Romero",
    "Duarte",
    "Ito",
    "Varga",
    "Walsh",
    "Larsen",
    "Dubois",
    "Reyes",
    "Sato",
    "Klein",
    "Popescu",
    "Ozturk",
    "Hughes",
    "Brennan",
]
CITIES = [
    "Lisbon",
    "Austin",
    "Osaka",
    "Nairobi",
    "Toronto",
    "Krakow",
    "Denver",
    "Lyon",
    "Seoul",
    "Porto",
    "Leeds",
    "Medellin",
    "Hamburg",
    "Perth",
    "Dublin",
    "Chennai",
    "Bergen",
    "Tucson",
    "Valencia",
    "Calgary",
]


def person_name(rng: random.Random, row: dict[str, Any]) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def choice(values: Sequence[Any], weights: Sequence[float] | None = None) -> Gen:
    return lambda rng, row: rng.choices(values, weights=weights)[0]


def integer(low: int, high: int) -> Gen:
    return lambda rng, row: rng.randint(low, high)


def real(low: float, high: float, digits: int = 1) -> Gen:
    return lambda rng, row: round(rng.uniform(low, high), digits)


def cents(median_dollars: float, spread: float = 0.6, floor_dollars: float = 1.0) -> Gen:
    """A log-normal dollar amount stored as integer cents."""
    return lambda rng, row: int(max(floor_dollars, rng.lognormvariate(math.log(median_dollars), spread)) * 100)


def date_between(start: str, end: str) -> Gen:
    first = dt.date.fromisoformat(start)
    days = (dt.date.fromisoformat(end) - first).days
    return lambda rng, row: (first + dt.timedelta(days=rng.randint(0, days))).isoformat()


def date_after(column: str, min_days: int, max_days: int) -> Gen:
    """A date a random number of days after another date column of the same row."""
    return lambda rng, row: (
        dt.date.fromisoformat(row[column]) + dt.timedelta(days=rng.randint(min_days, max_days))
    ).isoformat()


def flag(probability: float) -> Gen:
    return lambda rng, row: int(rng.random() < probability)


def word_pair(first: Sequence[str], second: Sequence[str]) -> Gen:
    return lambda rng, row: f"{rng.choice(first)} {rng.choice(second)}"


def nullable(gen: Gen, probability: float) -> Gen:
    """Leave the value NULL with the given probability."""
    return lambda rng, row: None if rng.random() < probability else gen(rng, row)


@dataclass(frozen=True)
class Column:
    name: str
    sql_type: Literal["INTEGER", "REAL", "TEXT"]
    role: Role
    label: str = ""  # how a question names it, e.g. "signup date"
    gen: Gen | None = None
    references: str = ""  # for role "fk": the parent table
    values: tuple[str, ...] = ()  # for role "category": every value it can take
    note: str = ""  # extra schema comment, e.g. a unit
    nulls: bool = False  # whether the generator can leave it NULL

    def comment(self) -> str:
        parts = [self.note] if self.note else []
        if self.role == "money":
            parts.append("amount in cents")
        if self.role == "date":
            parts.append("ISO date YYYY-MM-DD")
        if self.role == "flag":
            parts.append("1 = yes, 0 = no")
        if self.role == "category":
            parts.append("one of: " + ", ".join(f"'{v}'" for v in self.values))
        if self.nulls:
            parts.append("may be NULL")
        return "; ".join(parts)


@dataclass(frozen=True)
class Table:
    name: str
    singular: str
    plural: str
    columns: tuple[Column, ...]
    rows: tuple[int, int]  # row count range

    @property
    def pk(self) -> Column:
        return next(c for c in self.columns if c.role == "pk")

    def by_role(self, *roles: Role) -> list[Column]:
        return [c for c in self.columns if c.role in roles]

    def fks(self) -> list[Column]:
        return self.by_role("fk")

    def name_column(self) -> Column | None:
        names = self.by_role("name")
        return names[0] if names else None


@dataclass(frozen=True)
class Domain:
    name: str
    description: str
    tables: tuple[Table, ...] = field(default_factory=tuple)

    def table(self, name: str) -> Table:
        return next(t for t in self.tables if t.name == name)

    def children(self, parent: str) -> list[tuple[Table, Column]]:
        """Every (child table, fk column) pair that references the parent."""
        return [(t, c) for t in self.tables for c in t.fks() if c.references == parent]
