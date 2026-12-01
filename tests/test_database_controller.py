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
# - Ella Wulf
#
# This file header was last modified 30 Nov 2026.
"""Check the entry points the rest of the app uses to reach the database."""

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError, NoResultFound

from ece539_adaptive_study_g17.database.concept import Concept
from ece539_adaptive_study_g17.database.database_controller import DatabaseController
from ece539_adaptive_study_g17.database.field import DataType, Field, FieldColumn


@pytest.fixture
def controller(tmp_path: Path) -> DatabaseController:
    """Give each test its own empty database file, like the real app uses."""
    engine = create_engine("sqlite:///" + str(tmp_path / "test.db"))
    return DatabaseController(engine)


def make_capitals_field(
    controller: DatabaseController,
) -> tuple[Field, FieldColumn, FieldColumn]:
    """Create a field with a required, unique state and an optional capital."""
    field = controller.create_field("US capitals")
    state = controller.create_field_column(
        field.id, "State", DataType.Text, enforce_uniqueness=True, required=True
    )
    capital = controller.create_field_column(field.id, "Capital", DataType.Text)
    return field, state, capital


# Fields and field columns


def test_create_field(controller: DatabaseController) -> None:
    field = controller.create_field("Spanish")

    assert field.id is not None
    assert field.name == "Spanish"
    assert field.field_columns == []
    assert controller.get_field_by_id(field.id).name == "Spanish"


def test_field_names_are_unique(controller: DatabaseController) -> None:
    controller.create_field("Spanish")

    with pytest.raises(IntegrityError):
        controller.create_field("Spanish")
    # The failed insert is rolled back, so the database is still usable.
    assert controller.create_field("French").name == "French"


def test_get_missing_rows_raises(controller: DatabaseController) -> None:
    with pytest.raises(NoResultFound):
        controller.get_field_by_id(1)
    with pytest.raises(NoResultFound):
        controller.get_field_column_by_id(1)
    with pytest.raises(NoResultFound):
        controller.get_concept_by_id(1)
    with pytest.raises(NoResultFound):
        controller.get_fact(1, 1)


def test_create_field_column(controller: DatabaseController) -> None:
    field, state, capital = make_capitals_field(controller)

    assert state.name == "State"
    assert state.data_type == DataType.Text
    assert state.enforce_uniqueness
    assert state.required
    assert not capital.enforce_uniqueness
    assert not capital.required
    assert state.field.name == "US capitals"

    loaded = controller.get_field_column_by_id(capital.id)
    assert loaded.name == "Capital"
    assert loaded.field_id == field.id

    columns = controller.get_field_by_id(field.id).field_columns
    assert {column.name for column in columns} == {"State", "Capital"}


def test_field_column_needs_a_real_field(controller: DatabaseController) -> None:
    with pytest.raises(IntegrityError):
        controller.create_field_column(99, "State", DataType.Text)


def test_field_column_names_are_unique_per_field(
    controller: DatabaseController,
) -> None:
    spanish = controller.create_field("Spanish")
    french = controller.create_field("French")
    controller.create_field_column(spanish.id, "Word", DataType.Text)
    controller.create_field_column(french.id, "Word", DataType.Text)

    with pytest.raises(IntegrityError):
        controller.create_field_column(spanish.id, "Word", DataType.Text)


# Concepts and facts


def test_create_concept(controller: DatabaseController) -> None:
    field, _, _ = make_capitals_field(controller)

    concept = controller.create_concept(field.id)

    assert concept.field_id == field.id
    assert concept.facts == []
    assert concept.attempts == []
    assert {column.name for column in concept.field.field_columns} == {
        "State",
        "Capital",
    }


def test_concept_needs_a_real_field(controller: DatabaseController) -> None:
    with pytest.raises(IntegrityError):
        controller.create_concept(99)


def test_create_and_get_fact(controller: DatabaseController) -> None:
    field, state, capital = make_capitals_field(controller)
    concept = controller.create_concept(field.id)

    fact = controller.create_fact(concept.id, state.id, "Wisconsin", None)
    controller.create_fact(concept.id, capital.id, "Madison", None)

    assert fact.value_str == "Wisconsin"
    assert fact.field_column.name == "State"
    loaded = controller.get_fact(concept.id, capital.id)
    assert loaded.value_str == "Madison"
    assert loaded.value_blob is None
    assert loaded.field_column.name == "Capital"


def test_image_fact_uses_blob(controller: DatabaseController) -> None:
    field = controller.create_field("Flags")
    flag = controller.create_field_column(field.id, "Flag", DataType.Image)
    concept = controller.create_concept(field.id)
    image = b"\x89PNG fake image bytes"

    controller.create_fact(concept.id, flag.id, None, image)

    assert controller.get_fact(concept.id, flag.id).value_blob == image


def test_fact_value_must_match_data_type(controller: DatabaseController) -> None:
    field = controller.create_field("Flags")
    flag = controller.create_field_column(field.id, "Flag", DataType.Image)
    country = controller.create_field_column(field.id, "Country", DataType.Text)
    concept = controller.create_concept(field.id)

    with pytest.raises(ValueError, match="value_blob"):
        controller.create_fact(concept.id, flag.id, "not an image", None)
    with pytest.raises(ValueError, match="value_str"):
        controller.create_fact(concept.id, country.id, None, b"bytes")


def test_fact_column_must_be_in_concepts_field(
    controller: DatabaseController,
) -> None:
    capitals, _, _ = make_capitals_field(controller)
    spanish = controller.create_field("Spanish")
    word = controller.create_field_column(spanish.id, "Word", DataType.Text)
    concept = controller.create_concept(capitals.id)

    with pytest.raises(ValueError, match="field"):
        controller.create_fact(concept.id, word.id, "hola", None)


def test_one_fact_per_concept_and_column(controller: DatabaseController) -> None:
    field, state, _ = make_capitals_field(controller)
    concept = controller.create_concept(field.id)
    controller.create_fact(concept.id, state.id, "Wisconsin", None)

    with pytest.raises(IntegrityError):
        controller.create_fact(concept.id, state.id, "Iowa", None)


def test_unique_column_rejects_repeated_values(
    controller: DatabaseController,
) -> None:
    field, state, capital = make_capitals_field(controller)
    first = controller.create_concept(field.id)
    second = controller.create_concept(field.id)
    controller.create_fact(first.id, state.id, "Wisconsin", None)
    controller.create_fact(first.id, capital.id, "Madison", None)

    with pytest.raises(ValueError, match="State"):
        controller.create_fact(second.id, state.id, "Wisconsin", None)
    # Capital does not enforce uniqueness, so repeats are fine there.
    controller.create_fact(second.id, capital.id, "Madison", None)


# Validity and counting


def test_concept_is_valid_once_required_facts_are_filled(
    controller: DatabaseController,
) -> None:
    field, state, capital = make_capitals_field(controller)
    concept = controller.create_concept(field.id)

    assert not concept.valid
    assert controller.count_concepts() == 0

    # Filling only the optional column is not enough.
    controller.create_fact(concept.id, capital.id, "Madison", None)
    assert not controller.get_concept_by_id(concept.id).valid
    assert controller.count_concepts() == 0

    controller.create_fact(concept.id, state.id, "Wisconsin", None)
    assert controller.get_concept_by_id(concept.id).valid
    assert controller.count_concepts() == 1


def test_empty_fact_does_not_fill_a_required_column(
    controller: DatabaseController,
) -> None:
    field, state, _ = make_capitals_field(controller)
    concept = controller.create_concept(field.id)

    controller.create_fact(concept.id, state.id, None, None)

    assert not controller.get_concept_by_id(concept.id).valid
    assert controller.count_concepts() == 0


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_text_does_not_fill_a_required_column(
    controller: DatabaseController, blank: str
) -> None:
    field, state, _ = make_capitals_field(controller)
    concept = controller.create_concept(field.id)

    controller.create_fact(concept.id, state.id, blank, None)

    assert not controller.get_concept_by_id(concept.id).valid
    assert controller.count_concepts() == 0
    assert controller.get_concepts_for_selection() == []


def test_concept_without_required_columns_is_valid(
    controller: DatabaseController,
) -> None:
    field = controller.create_field("Notes")
    controller.create_field_column(field.id, "Note", DataType.Text)

    concept = controller.create_concept(field.id)

    assert concept.valid
    assert controller.count_concepts() == 1


def test_count_concepts_across_fields(controller: DatabaseController) -> None:
    capitals, state, _ = make_capitals_field(controller)
    for name in ["Wisconsin", "Iowa", "Ohio"]:
        concept = controller.create_concept(capitals.id)
        controller.create_fact(concept.id, state.id, name, None)
    controller.create_concept(capitals.id)  # missing its required state

    spanish = controller.create_field("Spanish")
    word = controller.create_field_column(
        spanish.id, "Word", DataType.Text, required=True
    )
    concept = controller.create_concept(spanish.id)
    controller.create_fact(concept.id, word.id, "hola", None)

    assert controller.count_concepts() == 4  # noqa: PLR2004


# Attempts and selection data


def test_add_attempt(controller: DatabaseController) -> None:
    field, _, _ = make_capitals_field(controller)
    concept = controller.create_concept(field.id)

    attempt = controller.add_attempt(
        concept.id, timestamp_ms=5000, response_time_ms=1200, was_correct=True
    )

    assert attempt.id is not None
    assert attempt.concept_id == concept.id
    assert attempt.timestamp_ms == 5000  # noqa: PLR2004
    assert attempt.response_time_ms == 1200  # noqa: PLR2004
    assert attempt.was_correct is True


def test_attempt_needs_a_real_concept(controller: DatabaseController) -> None:
    with pytest.raises(IntegrityError):
        controller.add_attempt(99, timestamp_ms=1, response_time_ms=1, was_correct=True)


def test_get_concept_by_id_loads_everything(controller: DatabaseController) -> None:
    field, state, capital = make_capitals_field(controller)
    concept = controller.create_concept(field.id)
    controller.create_fact(concept.id, state.id, "Wisconsin", None)
    controller.create_fact(concept.id, capital.id, "Madison", None)
    # Added out of order to check they come back in time order.
    controller.add_attempt(concept.id, 2000, 900, was_correct=False)
    controller.add_attempt(concept.id, 1000, 800, was_correct=True)

    loaded: Concept = controller.get_concept_by_id(concept.id)

    assert loaded.field.name == "US capitals"
    assert {fact.field_column.name: fact.value_str for fact in loaded.facts} == {
        "State": "Wisconsin",
        "Capital": "Madison",
    }
    assert [attempt.timestamp_ms for attempt in loaded.attempts] == [1000, 2000]


def test_concepts_for_selection_only_include_valid_concepts(
    controller: DatabaseController,
) -> None:
    field, state, _ = make_capitals_field(controller)
    ready = controller.create_concept(field.id)
    controller.create_fact(ready.id, state.id, "Wisconsin", None)
    not_ready = controller.create_concept(field.id)
    controller.add_attempt(ready.id, 1000, 1000, was_correct=False)
    controller.add_attempt(ready.id, 2000, 3000, was_correct=True)
    controller.add_attempt(not_ready.id, 1000, 1000, was_correct=True)

    data = controller.get_concepts_for_selection()

    assert [item.concept_id for item in data] == [ready.id]
    assert data[0].attempt_count == 2  # noqa: PLR2004
    assert data[0].accuracy == 0.5  # noqa: PLR2004
    assert data[0].avg_response_time_ms == 2000  # noqa: PLR2004
    assert data[0].correct_streak == 1


def test_concepts_for_selection_when_empty(controller: DatabaseController) -> None:
    assert controller.get_concepts_for_selection() == []
