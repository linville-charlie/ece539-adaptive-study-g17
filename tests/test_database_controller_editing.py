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
"""Check the database entry points that change stored rows.

The data page edits fields, field columns, concepts, and facts in place, so
these tests cover the calls that page makes.
"""

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import NoResultFound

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
    """Create a field with a unique state and an optional capital."""
    field = controller.create_field("US capitals")
    state = controller.create_field_column(
        field.id, "State", DataType.Text, enforce_uniqueness=True, required=True
    )
    capital = controller.create_field_column(field.id, "Capital", DataType.Text)
    return field, state, capital


# Fields


def test_get_fields_returns_every_field_by_name(controller: DatabaseController) -> None:
    controller.create_field("Spanish")
    controller.create_field("French")

    assert [field.name for field in controller.get_fields()] == ["French", "Spanish"]


def test_get_fields_returns_an_empty_list_when_there_are_none(
    controller: DatabaseController,
) -> None:
    assert controller.get_fields() == []


def test_get_fields_loads_the_columns(controller: DatabaseController) -> None:
    make_capitals_field(controller)

    (field,) = controller.get_fields()

    assert [column.name for column in field.field_columns] == ["State", "Capital"]


def test_rename_field(controller: DatabaseController) -> None:
    field = controller.create_field("US capitals")

    renamed = controller.rename_field(field.id, "Countries")

    assert renamed.name == "Countries"
    assert controller.get_field_by_id(field.id).name == "Countries"


def test_renaming_a_missing_field_raises(controller: DatabaseController) -> None:
    with pytest.raises(NoResultFound):
        controller.rename_field(1, "Countries")


# Field columns


def test_update_field_column_changes_only_what_is_given(
    controller: DatabaseController,
) -> None:
    _, state, _ = make_capitals_field(controller)

    updated = controller.update_field_column(state.id, name="State name")

    assert updated.name == "State name"
    assert updated.data_type is DataType.Text
    assert updated.enforce_uniqueness
    assert updated.required


def test_update_field_column_changes_every_setting(
    controller: DatabaseController,
) -> None:
    _, _, capital = make_capitals_field(controller)

    updated = controller.update_field_column(
        capital.id,
        name="Area",
        data_type=DataType.Numeric,
        enforce_uniqueness=True,
        required=True,
    )

    assert updated.name == "Area"
    assert updated.data_type is DataType.Numeric
    assert updated.enforce_uniqueness
    assert updated.required


def test_delete_field_column_takes_its_facts_with_it(
    controller: DatabaseController,
) -> None:
    field, state, _ = make_capitals_field(controller)
    concept = controller.create_concept(field.id)
    controller.create_fact(concept.id, state.id, "Wisconsin", None)

    controller.delete_field_column(state.id)

    assert controller.get_concepts_for_field(field.id)[0].facts == []
    with pytest.raises(NoResultFound):
        controller.get_field_column_by_id(state.id)


# Concepts


def test_get_concepts_for_field_returns_its_concepts_in_order(
    controller: DatabaseController,
) -> None:
    field, state, _ = make_capitals_field(controller)
    first = controller.create_concept(field.id)
    second = controller.create_concept(field.id)
    controller.create_fact(second.id, state.id, "Minnesota", None)

    concepts = controller.get_concepts_for_field(field.id)

    assert [concept.id for concept in concepts] == [first.id, second.id]
    assert len(concepts[1].facts) == 1


def test_get_concepts_for_field_ignores_other_fields(
    controller: DatabaseController,
) -> None:
    field, _, _ = make_capitals_field(controller)
    other = controller.create_field("Oceans")
    controller.create_concept(field.id)
    controller.create_concept(other.id)

    assert len(controller.get_concepts_for_field(field.id)) == 1


def test_delete_concept_takes_its_facts_with_it(controller: DatabaseController) -> None:
    field, state, _ = make_capitals_field(controller)
    concept = controller.create_concept(field.id)
    controller.create_fact(concept.id, state.id, "Wisconsin", None)

    controller.delete_concept(concept.id)

    assert controller.get_concepts_for_field(field.id) == []
    assert controller.count_concepts() == 0


# Facts


def test_update_fact(controller: DatabaseController) -> None:
    field, state, _ = make_capitals_field(controller)
    concept = controller.create_concept(field.id)
    controller.create_fact(concept.id, state.id, "Wisconsin", None)

    updated = controller.update_fact(concept.id, state.id, "Minnesota", None)

    assert updated.value_str == "Minnesota"
    assert controller.get_fact(concept.id, state.id).value_str == "Minnesota"


def test_a_fact_keeps_its_own_value(controller: DatabaseController) -> None:
    field, state, _ = make_capitals_field(controller)
    concept = controller.create_concept(field.id)
    controller.create_fact(concept.id, state.id, "Wisconsin", None)

    updated = controller.update_fact(concept.id, state.id, "Wisconsin", None)

    assert updated.value_str == "Wisconsin"


def test_update_fact_still_checks_where_the_value_is_stored(
    controller: DatabaseController,
) -> None:
    field, state, _ = make_capitals_field(controller)
    concept = controller.create_concept(field.id)
    controller.create_fact(concept.id, state.id, "Wisconsin", None)

    with pytest.raises(ValueError, match="value_str"):
        controller.update_fact(concept.id, state.id, None, b"picture")


def test_update_fact_still_checks_uniqueness(
    controller: DatabaseController,
) -> None:
    field, state, _ = make_capitals_field(controller)
    first = controller.create_concept(field.id)
    second = controller.create_concept(field.id)
    controller.create_fact(first.id, state.id, "Wisconsin", None)
    controller.create_fact(second.id, state.id, "Minnesota", None)

    with pytest.raises(ValueError, match="already has this value"):
        controller.update_fact(second.id, state.id, "Wisconsin", None)


def test_delete_fact(controller: DatabaseController) -> None:
    field, state, _ = make_capitals_field(controller)
    concept = controller.create_concept(field.id)
    controller.create_fact(concept.id, state.id, "Wisconsin", None)

    controller.delete_fact(concept.id, state.id)

    with pytest.raises(NoResultFound):
        controller.get_fact(concept.id, state.id)
