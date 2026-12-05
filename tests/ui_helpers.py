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
"""Small builders for the UI tests, so they need no database or model."""

import tkinter as tk

from ece539_adaptive_study_g17.database.concept import Concept
from ece539_adaptive_study_g17.database.fact import Fact
from ece539_adaptive_study_g17.database.field import DataType, Field, FieldColumn


def make_column(  # noqa: PLR0913
    field_column_id: int,
    name: str = "State",
    data_type: DataType = DataType.Text,
    *,
    enforce_uniqueness: bool = False,
    required: bool = False,
    field_id: int = 1,
) -> FieldColumn:
    """Build a field column without touching the database."""
    column = FieldColumn(
        field_id=field_id,
        name=name,
        data_type=data_type,
        enforce_uniqueness=enforce_uniqueness,
        required=required,
    )
    column.id = field_column_id
    column.facts = []
    return column


def make_field(
    field_id: int = 1,
    name: str = "US capitals",
    columns: list[FieldColumn] | None = None,
) -> Field:
    """Build a field with the given columns."""
    field = Field(name=name)
    field.id = field_id
    field.field_columns = [] if columns is None else columns
    return field


def make_concept(
    concept_id: int, field_id: int = 1, facts: list[Fact] | None = None
) -> Concept:
    """Build a concept, optionally already holding facts."""
    concept = Concept(field_id=field_id)
    concept.id = concept_id
    concept.facts = []
    concept.attempts = []
    for fact in facts or []:
        put_fact(concept, fact.field_column, fact.value_str or "")
    return concept


def make_fact(column: FieldColumn, value: str) -> Fact:
    """Build a fact for a column, not yet tied to a concept."""
    fact = Fact(
        field_column_id=column.id,
        field_column=column,
        value_str=value,
        value_blob=None,
    )
    return fact


def put_fact(concept: Concept, column: FieldColumn, value: str) -> Fact:
    """Attach a fact to a concept and a column, both ways round."""
    fact = make_fact(column, value)
    fact.concept_id = concept.id
    fact.concept = concept
    concept.facts.append(fact)
    column.facts.append(fact)
    return fact


def realize(widget: tk.Widget, root: tk.Tk, geometry: str = "1000x700") -> None:
    """Put a widget on screen and let Tk lay it out."""
    root.geometry(geometry)
    widget.pack(fill="both", expand=True)
    root.update()
