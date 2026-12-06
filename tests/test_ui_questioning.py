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
"""Check the study page against a stand-in question controller.

The controller is mocked throughout, so these tests say nothing about how
questions are chosen or marked.
"""

import tkinter as tk
from unittest.mock import MagicMock

import pytest
from ui_helpers import make_column, make_concept, put_fact, realize

from ece539_adaptive_study_g17.questions.answer import ShortAnswerAnswer
from ece539_adaptive_study_g17.questions.language_model_interface import AnswerResult
from ece539_adaptive_study_g17.questions.question import (
    Question,
    ShortAnswerQuestion,
)
from ece539_adaptive_study_g17.questions.question_controller import NoValidConceptsError
from ece539_adaptive_study_g17.ui.questioning import (
    NO_CONCEPTS_MESSAGE,
    RESULT_COLORS,
    QuestioningUIComponent,
)


def make_question(answer: str = "Madison") -> Question:
    """Build a short answer question about the capital of Wisconsin."""
    column = make_column(10, "Capital")
    concept = make_concept(100)
    fact = put_fact(concept, column, answer)
    return Question(concept, [], fact, ShortAnswerQuestion())


@pytest.fixture
def question() -> Question:
    """Give the tests a question to be asked."""
    return make_question()


@pytest.fixture
def question_controller(question: Question) -> MagicMock:
    """Give the page a question controller that marks every answer correct."""
    controller = MagicMock()
    controller.select_next_question.return_value = question
    controller.get_question_text.return_value = "What is the capital of Wisconsin?"
    controller.accept_question_answer.return_value = AnswerResult(
        is_correct=True, correct_answer="Madison"
    )
    return controller


@pytest.fixture
def component(root: tk.Tk, question_controller: MagicMock) -> QuestioningUIComponent:
    """Give the page an empty window to draw itself in."""
    page = QuestioningUIComponent(root, question_controller=question_controller)
    realize(page, root)
    return page


def shown(page: QuestioningUIComponent) -> bool:
    """Report whether a widget of the page is on screen."""
    return bool(page._no_concepts_frame.winfo_manager())


# Asking


def test_the_page_asks_a_question_when_first_shown(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    component.ensure_question()

    question_controller.select_next_question.assert_called_once_with()
    assert component._question_var.get() == "What is the capital of Wisconsin?"
    assert not shown(component)


def test_an_asked_question_stays_until_the_next_one_is_wanted(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    component.ensure_question()
    component.ensure_question()

    assert question_controller.select_next_question.call_count == 1


def test_the_next_question_replaces_the_asked_one(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    component.ensure_question()
    component._answer_var.set("Milwaukee")

    component.show_next_question()

    assert question_controller.select_next_question.call_count == 2  # noqa: PLR2004
    assert component._answer_var.get() == ""
    assert component._feedback_var.get() == ""


def test_a_changed_data_page_makes_the_next_question_fresh(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    component.ensure_question()

    component.notify_data_changed()
    component.ensure_question()

    assert question_controller.select_next_question.call_count == 2  # noqa: PLR2004


# Having nothing to ask about


def test_the_user_is_told_when_there_is_nothing_to_practice(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    question_controller.select_next_question.side_effect = NoValidConceptsError()

    component.ensure_question()

    assert shown(component)
    assert not component.has_concepts
    assert component._question_var.get() == ""


def test_the_user_can_no_longer_answer_when_there_is_nothing_to_practice(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    question_controller.select_next_question.side_effect = NoValidConceptsError()

    component.ensure_question()
    component.submit_answer()

    assert "disabled" in component._answer_entry.state()
    assert "disabled" in component._submit_button.state()
    question_controller.accept_question_answer.assert_not_called()


def test_the_user_is_directed_to_the_data_page(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    visited = []
    component._on_go_to_data = lambda: visited.append(True)
    question_controller.select_next_question.side_effect = NoValidConceptsError()
    component.ensure_question()

    component._go_to_data_button.invoke()

    assert visited == [True]


def test_the_message_names_what_to_add() -> None:
    for word in ("fields", "field columns", "concepts", "facts"):
        assert word in NO_CONCEPTS_MESSAGE.lower()


def test_a_refreshed_page_asks_a_fresh_question(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    component.ensure_question()

    component.refresh()

    assert question_controller.select_next_question.call_count == 2  # noqa: PLR2004


# Answering


def test_an_answer_is_passed_to_the_controller(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    component.ensure_question()
    component._answer_var.set("Madison")

    component.submit_answer()

    answer = question_controller.accept_question_answer.call_args.args[0]
    assert isinstance(answer, ShortAnswerAnswer)
    assert answer.payload() == "Madison"


def test_a_correct_answer_is_a_success(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    component.ensure_question()

    component.submit_answer()

    assert component._feedback_var.get() == "Correct!"
    colour = str(component._feedback_label.cget("foreground"))
    assert colour == RESULT_COLORS["correct"]


def test_a_wrong_answer_shows_the_right_one(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    question_controller.accept_question_answer.return_value = AnswerResult(
        is_correct=False, correct_answer="Madison"
    )
    component.ensure_question()

    component.submit_answer()

    assert "Madison" in component._feedback_var.get()
    assert str(component._feedback_label.cget("foreground")) == RESULT_COLORS["wrong"]


def test_the_explanation_is_shown_with_the_result(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    question_controller.accept_question_answer.return_value = AnswerResult(
        is_correct=False, correct_answer="Madison", explanation="It is in Wisconsin."
    )
    component.ensure_question()

    component.submit_answer()

    assert component._feedback_var.get().endswith("It is in Wisconsin.")


def test_a_question_can_only_be_answered_once(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    component.ensure_question()

    component.submit_answer()
    component.submit_answer()

    assert question_controller.accept_question_answer.call_count == 1


def test_an_answered_question_is_no_longer_open_for_answers(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    component.ensure_question()

    component.submit_answer()

    assert component.answered
    assert "disabled" in component._answer_entry.state()
    assert "disabled" in component._submit_button.state()


def test_the_next_question_opens_a_fresh_answer(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    component.ensure_question()
    component.submit_answer()

    component.show_next_question()

    assert not component.answered
    assert "disabled" not in component._answer_entry.state()
    assert "disabled" not in component._submit_button.state()


def test_enter_submits_the_answer(
    component: QuestioningUIComponent, question_controller: MagicMock
) -> None:
    component.ensure_question()

    handled = component._on_submit(None)  # ty: ignore[invalid-argument-type]

    assert question_controller.accept_question_answer.call_count == 1
    assert handled == "break"
