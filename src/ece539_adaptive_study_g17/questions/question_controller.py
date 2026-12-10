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
# This file header was last modified 3 Dec 2026.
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


MIN_TEXT_FACTS = 2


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


class LanguageModelError(Exception):
    """Raised when the language model cannot handle question text."""

    def __init__(self) -> None:
        """Create a LanguageModelError."""
        super().__init__()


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
        self._current = None
        self._asked_at_ms = 0
        self._first_submission_ms = None

    def select_next_question(self) -> Question:
        """Select the next question the user should see.

        Concepts with fewer than two text facts are skipped, since a question
        needs one fact to ask for and at least one to give as context.

        Raises:
            ValueError: If no stored concept can make a question.

        """
        candidates = self._database.get_concepts_for_selection()
        while candidates:
            concept_id = self._selector.select_concept(candidates)
            concept = self._database.get_concept_by_id(concept_id)
            facts = []
            for fact in concept.facts:
                if _usable_text(fact):
                    facts.append(fact)
            if len(facts) >= MIN_TEXT_FACTS:
                answer_fact = self._rng.choice(facts)
                context_facts = []
                for fact in facts:
                    if fact is not answer_fact:
                        context_facts.append(fact)
                question = Question(
                    concept=concept,
                    context_facts=context_facts,
                    answer_fact=answer_fact,
                    type=ShortAnswerQuestion(),
                )
                self._current = question
                self._first_submission_ms = None
                self._asked_at_ms = self._clock_ms()
                return question
            remaining_candidates = []
            for candidate in candidates:
                if candidate.concept_id != concept_id:
                    remaining_candidates.append(candidate)
            candidates = remaining_candidates
        raise NoValidConceptsError()

    def get_question_text(self, question: Question) -> str:
        """Have the language model phrase the question.

        The response timer restarts here, so model latency isn't counted against
        the learner
        """
        try:
            text = self._language_model.get_question_text(question)
        except ValueError as err:
            raise LanguageModelError() from err
        if question is self._current:
            self._asked_at_ms = self._clock_ms()
        return text

    def accept_question_answer(self, answer: Answer) -> AnswerResult:
        """Grade and save once, preserving response time across retries."""
        question = answer.question()

        if question is not self._current:
            message = "This question is no longer awaiting an answer."
            raise ValueError(message)

        if self._first_submission_ms is None:
            self._first_submission_ms = self._clock_ms()

        answered_at_ms = self._first_submission_ms
        response_time_ms = max(0, answered_at_ms - self._asked_at_ms)

        try:
            result = self._language_model.evaluate_question_answer(answer)
        except ValueError as error:
            raise LanguageModelError() from error

        self._database.add_attempt(
            concept_id=question.concept.id,
            timestamp_ms=answered_at_ms,
            response_time_ms=response_time_ms,
            was_correct=result.is_correct,
        )

        self._current = None
        self._first_submission_ms = None
        return result
