#   539g17 Adaptive Study Integration Project
#   Copyright (C) 2026  A. Kancherla, C. Linville, Q. Schultz, E. Wulf.
#
#   This program is free software: you can redistribute it and/or modify
#   it under the terms of the GNU Affero General Public License as published
#   by the Free Software Foundation, either version 3 of the License, or
#   (at your option) any later version.
#
#   This program is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#   GNU Affero General Public License for more details.
#
#   You should have received a copy of the GNU Affero General Public License
#   along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# Authors of this file:
#
# - Quentin Schultz
#
# This file header was last modified 1 Dec 2026.
"""Pieces shared by the UI's pages: labels, stored forms, and cell checks."""

from dataclasses import dataclass

from ece539_adaptive_study_g17.database.concept import BLANK_CHARACTERS, Concept
from ece539_adaptive_study_g17.database.fact import Fact
from ece539_adaptive_study_g17.database.field import DataType, FieldColumn

COPYRIGHT_TEXT = (
    "539g17 Adaptive Study - Copyright (C) 2026 A. Kancherla, C. Linville, "
    "Q. Schultz, E. Wulf. Licensed under the GNU AGPL v3 or later."
)

# Only these data types can be practiced: questions are short answer, so an
# image can neither be shown in a column nor answered in a text box.
SELECTABLE_DATA_TYPES: tuple[DataType, ...] = (
    DataType.Numeric,
    DataType.Text,
    DataType.Boolean,
)

DATA_TYPE_LABELS: dict[DataType, str] = {
    DataType.Numeric: "Numeric",
    DataType.Text: "Text",
    DataType.Boolean: "True/False",
}

# What a cell has to look like to fit its column, for error messages.
DATA_TYPE_EXPECTATIONS: dict[DataType, str] = {
    DataType.Numeric: "a number",
    DataType.Text: "text",
    DataType.Boolean: "true or false",
}

COLUMN_TYPE_BY_LABEL: dict[str, DataType] = {
    label: data_type for data_type, label in DATA_TYPE_LABELS.items()
}

# True/false facts are stored exactly as these strings, whatever was typed.
BOOLEAN_TRUE_TEXT = "True"
BOOLEAN_FALSE_TEXT = "False"
_TRUE_TEXTS = frozenset({"true", "t", "yes", "y", "1"})
_FALSE_TEXTS = frozenset({"false", "f", "no", "n", "0"})

WARNING_SYMBOL = "\u26a0"


@dataclass(frozen=True, slots=True)
class ColumnDraft:
    """What the user filled in for a field column."""

    name: str
    data_type: DataType
    enforce_uniqueness: bool = False
    required: bool = False


@dataclass(frozen=True, slots=True)
class CellIssue:
    """A problem with one cell of a concept that stops it being asked about."""

    field_column_id: int
    message: str


def is_blank(text: str | None) -> bool:
    """Return if the text holds no meaningful value."""
    return text is None or text.strip(BLANK_CHARACTERS) == ""


def parse_boolean(text: str) -> bool:
    """Read a true/false value written in any common form.

    Raises:
        ValueError: If the text is neither a true nor a false value.

    """
    lowered = text.strip().lower()
    if lowered in _TRUE_TEXTS:
        return True
    if lowered in _FALSE_TEXTS:
        return False
    msg = f"{text.strip()!r} is not true or false."
    raise ValueError(msg)


def normalize_value(data_type: DataType, text: str) -> str:
    """Check that text fits a data type and return it in the stored form.

    Raises:
        ValueError: If the text does not fit the data type.

    """
    if data_type not in SELECTABLE_DATA_TYPES:
        msg = f"{data_type.name} columns are not supported yet."
        raise ValueError(msg)

    stripped = text.strip(BLANK_CHARACTERS)
    if data_type is DataType.Numeric:
        try:
            float(stripped)
        except ValueError:
            msg = f"{stripped!r} is not a number."
            raise ValueError(msg) from None
        return stripped
    if data_type is DataType.Boolean:
        return BOOLEAN_TRUE_TEXT if parse_boolean(stripped) else BOOLEAN_FALSE_TEXT
    return stripped


def find_fact(concept: Concept, field_column_id: int) -> Fact | None:
    """Return the fact a concept holds in a column, if it holds one."""
    for fact in concept.facts:
        if fact.field_column_id == field_column_id:
            return fact
    return None


def fact_text(concept: Concept, field_column: FieldColumn) -> str | None:
    """Return the text value a concept holds in a column, if any."""
    fact = find_fact(concept, field_column.id)
    return None if fact is None else fact.value_str


def concept_issues(
    concept: Concept,
    field_columns: list[FieldColumn],
    concepts: list[Concept] | None = None,
) -> list[CellIssue]:
    """List what stops a concept being valid enough to ask a question about.

    A concept has an issue when a required column is empty, when a value does
    not fit its column's data type, or when a column that enforces uniqueness
    holds a value another concept also holds.

    Args:
        concept: The concept to check.
        field_columns: The provider's field columns, in display order.
        concepts: The other concepts of the field. When omitted, only values the
            concept itself holds are compared, so uniqueness goes unchecked.

    """
    duplicates = _duplicate_values(field_columns, concepts or [])
    issues: list[CellIssue] = []
    for column in field_columns:
        text = fact_text(concept, column)
        if text is None or is_blank(text):
            if column.required:
                issues.append(CellIssue(column.id, f"{column.name} needs a value."))
            continue
        try:
            value = normalize_value(column.data_type, text)
        except ValueError:
            expectation = DATA_TYPE_EXPECTATIONS.get(column.data_type, "valid")
            issues.append(CellIssue(column.id, f"{column.name} must be {expectation}."))
            continue
        if column.enforce_uniqueness and (column.id, value) in duplicates:
            issues.append(
                CellIssue(column.id, f"{column.name} must not repeat a value.")
            )
    return issues


def _duplicate_values(
    field_columns: list[FieldColumn], concepts: list[Concept]
) -> set[tuple[int, str]]:
    """Return the (column id, value) pairs more than one concept holds."""
    unique_columns = [column for column in field_columns if column.enforce_uniqueness]
    seen: set[tuple[int, str]] = set()
    duplicates: set[tuple[int, str]] = set()
    for concept in concepts:
        for column in unique_columns:
            text = fact_text(concept, column)
            if text is None or is_blank(text):
                continue
            try:
                value = normalize_value(column.data_type, text)
            except ValueError:
                continue
            key = (column.id, value)
            if key in seen:
                duplicates.add(key)
            seen.add(key)
    return duplicates
