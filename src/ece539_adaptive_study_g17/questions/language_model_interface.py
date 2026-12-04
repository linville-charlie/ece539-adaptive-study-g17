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
# - Charlie Linville
#
# This file header was last modified 2 Dec 2026.
"""Interface for short-answer question generation and grading."""

from dataclasses import dataclass
from typing import Protocol

from ece539_adaptive_study_g17.questions.answer import Answer
from ece539_adaptive_study_g17.questions.question import Question


@dataclass(frozen=True, slots=True)
class AnswerResult:
    """Result of grading a learner's answer."""

    is_correct: bool
    correct_answer: str  # to show the user
    explanation: str | None = None


class LanguageModelInterface(Protocol):
    """Generate a short-answer question and grade its response."""

    def start(self) -> None:
        """Make the model available before the app opens."""
        ...

    def stop(self) -> None:
        """Release a model server started by the app."""
        ...

    def get_question_text(self, question: Question) -> str:
        """Return question text for the selected concept."""
        ...

    def evaluate_question_answer(self, answer: Answer) -> AnswerResult:
        """Check the learner's answer."""
        ...
