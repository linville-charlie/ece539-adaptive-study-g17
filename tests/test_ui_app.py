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
"""Check the window that shares the study and data pages."""

import tkinter as tk
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from ui_helpers import make_column, make_concept, make_field, put_fact

from ece539_adaptive_study_g17.database.database_controller import DatabaseController
from ece539_adaptive_study_g17.questions.question_controller import (
    NoValidConceptsError,
    QuestionController,
)
from ece539_adaptive_study_g17.ui.common import COPYRIGHT_TEXT
from ece539_adaptive_study_g17.ui.ui_app import DATA_PAGE, STUDY_PAGE, UIApp


@pytest.fixture
def question_controller() -> MagicMock:
    """Give the window a question controller with nothing to ask about."""
    controller = MagicMock(spec=QuestionController)
    controller.select_next_question.side_effect = NoValidConceptsError()
    return controller


@pytest.fixture
def database_controller() -> MagicMock:
    """Give the window a database controller holding one field."""
    state = make_column(10, "State", required=True)
    capital = make_column(11, "Capital")
    field = make_field(1, "US capitals", [state, capital])
    concept = make_concept(100)
    put_fact(concept, state, "Wisconsin")
    put_fact(concept, capital, "Madison")

    controller = MagicMock(spec=DatabaseController)
    controller.get_fields.return_value = [field]
    controller.get_concepts_for_field.return_value = [concept]
    return controller


@pytest.fixture
def app(
    requires_display: None,
    question_controller: MagicMock,
    database_controller: MagicMock,
) -> Iterator[UIApp]:
    """Give the tests a window, hidden and laid out."""
    window = UIApp(question_controller, database_controller)
    window.withdraw()
    window.update()
    try:
        yield window
    finally:
        window.destroy()


def test_the_window_opens_on_the_study_page(app: UIApp) -> None:
    assert app.page == STUDY_PAGE
    assert app.questioning_component.winfo_manager()
    assert not app.concept_management_component.winfo_manager()


def test_the_data_page_replaces_the_study_page(app: UIApp) -> None:
    app.show_data_page()

    assert app.page == DATA_PAGE
    assert app.concept_management_component.winfo_manager()
    assert not app.questioning_component.winfo_manager()


def test_the_study_page_can_be_returned_to(app: UIApp) -> None:
    app.show_data_page()

    app.show_study_page()

    assert app.page == STUDY_PAGE
    assert app.questioning_component.winfo_manager()


def test_the_data_page_loads_the_stored_fields(
    app: UIApp, database_controller: MagicMock
) -> None:
    app.show_data_page()

    database_controller.get_fields.assert_called()


def test_the_copyright_line_is_on_the_study_page(app: UIApp) -> None:
    labels = [
        widget.cget("text")
        for widget in app.winfo_children()
        if isinstance(widget, tk.ttk.Label)  # ty: ignore[possibly-missing-submodule]
    ]

    assert COPYRIGHT_TEXT in labels


def test_the_copyright_line_names_the_authors_and_license() -> None:
    assert "Kancherla" in COPYRIGHT_TEXT
    assert "Schultz" in COPYRIGHT_TEXT
    assert "AGPL" in COPYRIGHT_TEXT


def test_the_study_page_directs_the_user_to_the_data_page(app: UIApp) -> None:
    app.questioning_component._go_to_data_button.invoke()
    app.update()

    assert app.page == DATA_PAGE


def test_changing_data_makes_the_next_question_use_it(
    app: UIApp, question_controller: MagicMock
) -> None:
    app.show_data_page()
    app.concept_management_component.rename_field("Countries")
    app.show_study_page()

    assert question_controller.select_next_question.call_count == 2  # noqa: PLR2004


def test_the_data_page_has_no_concepts_of_a_field_with_none(
    app: UIApp, database_controller: MagicMock
) -> None:
    database_controller.get_fields.return_value = [make_field(2, "Oceans")]
    database_controller.get_concepts_for_field.return_value = []

    app.show_data_page()

    assert app.concept_management_component._tree.get_children() == ()
