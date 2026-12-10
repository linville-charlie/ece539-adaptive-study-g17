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
"""Check the data page against a stand-in database controller.

The controller is mocked throughout, so these tests say nothing about how data
is stored: they only check what the page asks the controller to do.
"""

import tkinter as tk
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from ui_helpers import make_column, make_concept, make_field, put_fact, realize

from ece539_adaptive_study_g17.database.concept import Concept
from ece539_adaptive_study_g17.database.database_controller import DatabaseController
from ece539_adaptive_study_g17.database.field import DataType, Field
from ece539_adaptive_study_g17.ui.common import WARNING_SYMBOL, ColumnDraft
from ece539_adaptive_study_g17.ui.concepts import (
    NEW_FIELD_LABEL,
    ConceptManagementUIComponent,
)


@pytest.fixture
def database_controller() -> MagicMock:
    """Give the page a database controller that stores nothing."""
    controller = MagicMock(spec=DatabaseController)
    controller.get_fields.return_value = []
    controller.get_concepts_for_field.return_value = []
    return controller


@pytest.fixture
def component(
    root: tk.Tk, database_controller: MagicMock
) -> Iterator[ConceptManagementUIComponent]:
    """Give the page an empty window to draw itself in."""
    page = ConceptManagementUIComponent(root, database_controller=database_controller)
    realize(page, root)
    yield page
    page.destroy()


def show_field(
    component: ConceptManagementUIComponent,
    database_controller: MagicMock,
    field: Field,
    concepts: list[Concept] | None = None,
) -> None:
    """Make the page show a field, as if it had just been read back."""
    database_controller.get_fields.return_value = [field]
    database_controller.get_concepts_for_field.return_value = concepts or []
    component.reload()


@pytest.fixture
def capitals(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> tuple[ConceptManagementUIComponent, MagicMock, Field, list[Concept]]:
    """Give the page a field of two columns and two concepts."""
    state = make_column(10, "State", required=True, enforce_uniqueness=True)
    capital = make_column(11, "Capital", required=True)
    field = make_field(1, "US capitals", [state, capital])
    complete = make_concept(100)
    put_fact(complete, state, "Wisconsin")
    put_fact(complete, capital, "Madison")
    incomplete = make_concept(101)
    put_fact(incomplete, state, "Minnesota")
    show_field(component, database_controller, field, [complete, incomplete])
    return component, database_controller, field, [complete, incomplete]


# Opening the page


def test_page_starts_without_a_field(component: ConceptManagementUIComponent) -> None:
    assert component.field is None
    assert component.columns == []
    assert component.concepts == []


def test_selector_offers_a_new_field_when_there_are_none(
    component: ConceptManagementUIComponent,
) -> None:
    assert component._field_selector["values"] == (NEW_FIELD_LABEL,)
    assert component._field_selector.get() == NEW_FIELD_LABEL


def test_name_box_is_disabled_without_a_field(
    component: ConceptManagementUIComponent,
) -> None:
    assert component._field_name_entry.instate(["disabled"])


def test_the_first_field_is_shown_by_default(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(component, database_controller, make_field(1, "US capitals"))

    assert component.field is not None
    assert component.field.name == "US capitals"
    assert component._field_name_var.get() == "US capitals"
    assert component._field_selector.get() == "US capitals"


def test_the_shown_field_survives_a_reload(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    first = make_field(1, "Spanish")
    second = make_field(2, "US capitals")
    database_controller.get_fields.return_value = [first, second]
    component.reload()
    component.show_field(2)
    component.reload()

    assert component.field is not None
    assert component.field.id == 2  # noqa: PLR2004


# Fields


def test_creating_a_field_stores_it_and_shows_it(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    field = make_field(7, "Capitals")
    database_controller.create_field.return_value = field
    database_controller.get_fields.return_value = [field]

    created = component.create_field("  Capitals ")

    database_controller.create_field.assert_called_once_with("Capitals")
    assert created is field
    assert component.field is field
    assert component._field_name_var.get() == "Capitals"


def test_a_field_needs_a_name(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    with pytest.raises(ValueError, match="needs a name"):
        component.create_field("   ")

    database_controller.create_field.assert_not_called()


def test_renaming_a_field_is_saved(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    field = make_field(1, "Countries")
    show_field(component, database_controller, field)
    database_controller.rename_field.side_effect = lambda _field_id, name: setattr(
        field, "name", name
    )

    component.rename_field(" US capitals ")

    database_controller.rename_field.assert_called_once_with(1, "US capitals")
    assert component._field_name_var.get() == "US capitals"


def test_renaming_to_the_same_name_writes_nothing(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(component, database_controller, make_field(1, "US capitals"))

    component.rename_field("US capitals")

    database_controller.rename_field.assert_not_called()


def test_a_field_cannot_be_renamed_to_blank(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(component, database_controller, make_field(1, "US capitals"))

    with pytest.raises(ValueError, match="needs a name"):
        component.rename_field("  ")


def test_a_field_cannot_be_renamed_when_none_is_shown(
    component: ConceptManagementUIComponent,
) -> None:
    with pytest.raises(ValueError, match="no field"):
        component.rename_field("Capitals")


def test_showing_a_missing_field_says_so(
    component: ConceptManagementUIComponent,
) -> None:
    with pytest.raises(ValueError, match="no field 99"):
        component.show_field(99)


# Field columns


def test_adding_a_column_stores_its_settings(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(component, database_controller, make_field(1, "US capitals"))
    database_controller.create_field_column.return_value = make_column(10, "State")

    component.create_column(
        ColumnDraft("State", DataType.Text, enforce_uniqueness=True, required=True)
    )

    database_controller.create_field_column.assert_called_once_with(
        1, "State", DataType.Text, enforce_uniqueness=True, required=True
    )


def test_a_column_needs_a_name(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(component, database_controller, make_field(1, "US capitals"))

    with pytest.raises(ValueError, match="needs a name"):
        component.create_column(ColumnDraft("  ", DataType.Text))

    database_controller.create_field_column.assert_not_called()


def test_a_column_name_is_used_once(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(
        component,
        database_controller,
        make_field(1, "US capitals", [make_column(10, "State")]),
    )

    with pytest.raises(ValueError, match="already a column"):
        component.create_column(ColumnDraft("State", DataType.Text))


def test_image_columns_cannot_be_added(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(component, database_controller, make_field(1, "US capitals"))

    with pytest.raises(ValueError, match="numeric, text, and true/false"):
        component.create_column(ColumnDraft("Flag", DataType.Image))

    database_controller.create_field_column.assert_not_called()


def test_a_column_needs_a_field(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    with pytest.raises(ValueError, match="Create or select a field"):
        component.create_column(ColumnDraft("State", DataType.Text))


def test_editing_a_column_sends_the_new_settings(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(
        component,
        database_controller,
        make_field(1, "US capitals", [make_column(10, "State")]),
    )

    component.update_column(
        10, ColumnDraft("State name", DataType.Text, enforce_uniqueness=True)
    )

    database_controller.update_field_column.assert_called_once_with(
        10,
        name="State name",
        data_type=DataType.Text,
        enforce_uniqueness=True,
        required=False,
    )


def test_a_column_cannot_take_another_columns_name(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(
        component,
        database_controller,
        make_field(
            1, "US capitals", [make_column(10, "State"), make_column(11, "Capital")]
        ),
    )

    with pytest.raises(ValueError, match="already a column"):
        component.update_column(11, ColumnDraft("State", DataType.Text))


def test_deleting_a_column_stores_nothing_about_it(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(
        component,
        database_controller,
        make_field(1, "US capitals", [make_column(10, "State")]),
    )

    component.delete_column(10)

    database_controller.delete_field_column.assert_called_once_with(10)


def test_deleting_a_missing_column_says_so(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(component, database_controller, make_field(1, "US capitals"))

    with pytest.raises(ValueError, match="no column 10"):
        component.delete_column(10)


def test_the_grid_shows_one_column_per_field_column(
    capitals: tuple, root: tk.Tk
) -> None:
    component, _, field, _ = capitals
    root.update()

    assert list(component._tree["columns"]) == ["status", "10", "11"]
    headings = [
        component._tree.heading(str(column.id))["text"]
        for column in field.field_columns
    ]
    assert headings[0].startswith("State")
    assert "Text" in headings[0]


# Concepts


def test_adding_a_concept_stores_it_in_the_shown_field(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(
        component,
        database_controller,
        make_field(1, "US capitals", [make_column(10, "State")]),
    )
    database_controller.create_concept.return_value = make_concept(100)

    component.create_concept()

    database_controller.create_concept.assert_called_once_with(1)


def test_concepts_need_a_column_first(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    show_field(component, database_controller, make_field(1, "US capitals"))

    with pytest.raises(ValueError, match="Add a column"):
        component.create_concept()


def test_deleting_a_concept_removes_it(
    capitals: tuple,
) -> None:
    component, database_controller, _, concepts = capitals

    component.delete_concept(concepts[1].id)

    database_controller.delete_concept.assert_called_once_with(101)


def test_deleting_a_missing_concept_says_so(capitals: tuple) -> None:
    component, _, _, _ = capitals

    with pytest.raises(ValueError, match="no concept 999"):
        component.delete_concept(999)


def test_each_concept_is_a_row(capitals: tuple) -> None:
    component, _, _, _ = capitals

    assert component._tree.get_children() == ("100", "101")


def test_a_row_shows_the_fact_text(capitals: tuple) -> None:
    component, _, _, _ = capitals

    assert component._tree.set("100", "10") == "Wisconsin"
    assert component._tree.set("100", "11") == "Madison"


def test_an_incomplete_concept_is_marked_as_a_warning(capitals: tuple) -> None:
    component, _, _, _ = capitals

    assert component._tree.item("101", "tags") == ("invalid",)
    assert component._tree.set("101", "status") == WARNING_SYMBOL
    assert component._tree.item("100", "tags") in ((), "")


def test_the_cell_that_causes_the_problem_is_marked(capitals: tuple) -> None:
    component, _, _, _ = capitals

    assert component._tree.set("101", "11").startswith(WARNING_SYMBOL)
    assert component._tree.set("100", "11") == "Madison"


def test_concept_issues_are_reported_per_concept(capitals: tuple) -> None:
    component, _, _, concepts = capitals

    assert component.issues_for(concepts[0]) == []
    issues = component.issues_for(concepts[1])
    assert [issue.field_column_id for issue in issues] == [11]


# Facts


def test_a_new_value_creates_a_fact(capitals: tuple) -> None:
    component, database_controller, _, _ = capitals

    component.set_fact_value(101, 11, "Saint Paul")

    database_controller.create_fact.assert_called_once_with(101, 11, "Saint Paul", None)


def test_an_existing_value_updates_its_fact(capitals: tuple) -> None:
    component, database_controller, _, _ = capitals

    component.set_fact_value(100, 11, "Milwaukee")

    database_controller.update_fact.assert_called_once_with(100, 11, "Milwaukee", None)


def test_clearing_a_cell_deletes_its_fact(capitals: tuple) -> None:
    component, database_controller, _, _ = capitals

    component.set_fact_value(100, 11, "   ")

    database_controller.delete_fact.assert_called_once_with(100, 11)


def test_clearing_an_empty_cell_writes_nothing(capitals: tuple) -> None:
    component, database_controller, _, _ = capitals

    component.set_fact_value(101, 11, "")

    database_controller.create_fact.assert_not_called()
    database_controller.update_fact.assert_not_called()
    database_controller.delete_fact.assert_not_called()


def test_a_value_of_the_wrong_type_is_refused(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    area = make_column(12, "Area", DataType.Numeric)
    field = make_field(1, "States", [area])
    concept = make_concept(100)
    show_field(component, database_controller, field, [concept])

    with pytest.raises(ValueError, match="is not a number"):
        component.set_fact_value(100, 12, "big")

    database_controller.create_fact.assert_not_called()
    database_controller.update_fact.assert_not_called()


@pytest.mark.parametrize(("typed", "stored"), [("yes", "True"), ("F", "False")])
def test_true_and_false_values_are_stored_the_same_way(
    component: ConceptManagementUIComponent,
    database_controller: MagicMock,
    typed: str,
    stored: str,
) -> None:
    coastal = make_column(13, "Coastal", DataType.Boolean)
    field = make_field(1, "States", [coastal])
    concept = make_concept(100)
    show_field(component, database_controller, field, [concept])

    component.set_fact_value(100, 13, typed)

    database_controller.create_fact.assert_called_once_with(100, 13, stored, None)


def test_numbers_are_stored_without_padding(
    component: ConceptManagementUIComponent, database_controller: MagicMock
) -> None:
    area = make_column(12, "Area", DataType.Numeric)
    concept = make_concept(100)
    show_field(
        component, database_controller, make_field(1, "States", [area]), [concept]
    )

    component.set_fact_value(100, 12, " 65498 ")

    database_controller.create_fact.assert_called_once_with(100, 12, "65498", None)


def test_saving_says_so_in_the_status_line(capitals: tuple) -> None:
    component, _, _, _ = capitals

    component.set_fact_value(101, 11, "Saint Paul")

    assert "Capital" in component._status_var.get()


def test_a_value_for_a_missing_column_is_refused(capitals: tuple) -> None:
    component, _, _, _ = capitals

    with pytest.raises(ValueError, match="no column 99"):
        component.set_fact_value(100, 99, "anything")


# Editing in the grid


def test_a_cell_editor_opens_with_the_current_value(capitals: tuple) -> None:
    component, _, _, _ = capitals

    try:
        editor = component.begin_cell_edit(100, 11)
    except ValueError:  # pragma: no cover - only without a visible window
        pytest.skip("the cell is not on screen in this environment")

    assert editor.get() == "Madison"


def test_confirming_a_cell_saves_it(capitals: tuple) -> None:
    component, database_controller, _, _ = capitals
    try:
        editor = component.begin_cell_edit(100, 11)
    except ValueError:  # pragma: no cover - only without a visible window
        pytest.skip("the cell is not on screen in this environment")
    editor.delete(0, "end")
    editor.insert(0, "Milwaukee")

    component._commit_cell_edit()

    database_controller.update_fact.assert_called_once_with(100, 11, "Milwaukee", None)
    assert component._cell_editor is None


def test_a_refused_cell_keeps_the_editor_open(capitals: tuple) -> None:
    component, database_controller, _, _ = capitals
    database_controller.update_fact.side_effect = ValueError(
        "Another concept already has this value in State."
    )
    try:
        editor = component.begin_cell_edit(100, 10)
    except ValueError:  # pragma: no cover - only without a visible window
        pytest.skip("the cell is not on screen in this environment")
    editor.delete(0, "end")
    editor.insert(0, "Minnesota")

    component._commit_cell_edit()

    assert component._cell_editor is not None
    assert "already has this value" in component._status_var.get()


def test_cancelling_a_cell_writes_nothing(capitals: tuple) -> None:
    component, database_controller, _, _ = capitals
    try:
        editor = component.begin_cell_edit(100, 11)
    except ValueError:  # pragma: no cover - only without a visible window
        pytest.skip("the cell is not on screen in this environment")
    editor.delete(0, "end")
    editor.insert(0, "Green Bay")

    component._on_cell_cancelled(tk.Event())

    database_controller.update_fact.assert_not_called()
    assert component._cell_editor is None


def test_tabbing_moves_to_the_next_column(capitals: tuple) -> None:
    component, _, _, _ = capitals
    try:
        component.begin_cell_edit(100, 10)
    except ValueError:  # pragma: no cover - only without a visible window
        pytest.skip("the cell is not on screen in this environment")

    component._on_cell_tabbed(tk.Event())

    assert component._editing == (100, 11)
