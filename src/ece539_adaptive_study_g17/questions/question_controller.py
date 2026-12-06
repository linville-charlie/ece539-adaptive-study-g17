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
# - Aniketh Kancherla
# - Quentin Schultz
# - Ella Wulf
#
# This file header was last modified 6 Dec 2026.
"""Management of the questioning system.

The controller runs one ask-answer-update loop:

1. `select_next_question` has the LSTM `ConceptSelector` choose the concept the
   learner is most likely to get wrong, then picks one of that concept's facts
   as the answer and keeps the rest as context.
2. `get_question_text` has the Qwen generator phrase the question.
3. `accept_question_answer` has Qwen grade the response, then stores the attempt
   (correctness and response time) so the next LSTM prediction sees it.
"""

import random
import time
from collections.abc import Callable

from ece539_adaptive_study_g17.database.concept import BLANK_CHARACTERS
from ece539_adaptive_study_g17.database.database_controller import DatabaseController
from ece539_adaptive_study_g17.database.fact import Fact
from ece539_adaptive_study_g17.database.field import DataType
from ece539_adaptive_study_g17.questions.answer import Answer
from ece539_adaptive_study_g17.questions.concept_selector import ConceptSelector
from ece539_adaptive_study_g17.questions.language_model_interface import (
    AnswerResult,
    LanguageModelInterface,
)
from ece539_adaptive_study_g17.questions.question import Question, ShortAnswerQuestion
from ece539_adaptive_study_g17.questions.qwen_generator import QwenQuestionGenerator


def _usable_text(fact: Fact) -> bool:
    """Return if a fact holds non-blank text the language model can read."""
    return (
        fact.field_column.data_type != DataType.Image
        and fact.value_str is not None
        and fact.value_str.strip(BLANK_CHARACTERS) != ""
    )


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


class NoValidConceptsError(Exception):
    """Raised when no valid concept exists to build a question from."""

    def __init__(self) -> None:
        """Explain why no question could be made."""
        super().__init__(
            "There are no valid concepts to ask a question about. "
            "Add concepts in the data page first."
        )


class LanguageModelError(ValueError):
    """Describe a retryable invalid language-model response."""

    def __init__(
        self, message: str = "The language model could not handle this request."
    ) -> None:
        """Keep the UI branch's explicit error type and preserve a useful message."""
        super().__init__(message)


class QuestionController:
    """Manages the questioning system."""

    def __init__(
        self,
        database_controller: DatabaseController,
        concept_selector: ConceptSelector,
        language_model: LanguageModelInterface | None = None,
        clock_ms: Callable[[], int] = _now_ms,
        rng: random.Random | None = None,
    ) -> None:
        """Create a question controller.

        Args:
            database_controller: Source of concepts and sink for attempts.
            concept_selector: The trained LSTM selector.
            language_model: Phrases questions and grades answers; defaults to the
                local Qwen server.
            clock_ms: Current time in milliseconds.
            rng: Random source for choosing which fact to ask for.

        """
        self._database = database_controller
        self._selector = concept_selector
        self._language_model = language_model or QwenQuestionGenerator()
        self._clock_ms = clock_ms
        self._rng = rng or random.Random()
        self._current: Question | None = None
        self._asked_at_ms = 0

    def select_next_question(self) -> Question:
        """Select the next question the user should see.

        Concepts with fewer than two text facts are skipped, since a question
        needs one fact to ask for and at least one to give as context.

        Raises:
            NoValidConceptsError: If no stored concept can make a question.

        """
        candidates = self._database.get_concepts_for_selection()
        while candidates:
            concept_id = self._selector.select_concept(candidates)
            concept = self._database.get_concept_by_id(concept_id)
            facts = [fact for fact in concept.facts if _usable_text(fact)]
            if len(facts) >= 2:  # noqa: PLR2004
                answer_fact = self._rng.choice(facts)
                question = Question(
                    concept=concept,
                    context_facts=[fact for fact in facts if fact is not answer_fact],
                    answer_fact=answer_fact,
                    type=ShortAnswerQuestion(),
                )
                self._current = question
                self._asked_at_ms = self._clock_ms()
                return question
            candidates = [c for c in candidates if c.concept_id != concept_id]
        # msg = "No concept has at least two text facts to build a question from."
        raise NoValidConceptsError()

    def get_question_text(self, question: Question) -> str:
        """Have the language model phrase the question.

        The response timer restarts here, so model latency isn't counted against
        the learner
        """
        try:
            text = self._language_model.get_question_text(question)
        except ValueError as error:
            raise LanguageModelError(str(error)) from error
        if question is self._current:
            self._asked_at_ms = self._clock_ms()
        return text

    def accept_question_answer(self, answer: Answer) -> AnswerResult:
        """Grade the answer and store the attempt for the next prediction."""
        question = answer.question()
        answered_at_ms = self._clock_ms()
        # Unknown questions have no timer; record zero response time for them.
        asked_at_ms = self._asked_at_ms if question is self._current else answered_at_ms
        try:
            result = self._language_model.evaluate_question_answer(answer)
        except (OSError, ValueError, RuntimeError) as error:
            # Keep the current question retryable and exclude failed model latency.
            if question is self._current:
                self._asked_at_ms += max(0, self._clock_ms() - answered_at_ms)
            if isinstance(error, ValueError):
                raise LanguageModelError(str(error)) from error
            raise
        self._database.add_attempt(
            concept_id=question.concept.id,
            timestamp_ms=answered_at_ms,
            response_time_ms=max(0, answered_at_ms - asked_at_ms),
            was_correct=result.is_correct,
        )
        if question is self._current:
            self._current = None
        return result
