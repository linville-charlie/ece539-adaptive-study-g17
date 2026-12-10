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
"""The main ask-answer-eval-repeat loop of the program."""

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from ece539_adaptive_study_g17.questions.answer import ShortAnswerAnswer
from ece539_adaptive_study_g17.questions.question import Question
from ece539_adaptive_study_g17.questions.question_controller import (
    LanguageModelError,
    NoValidConceptsError,
    QuestionController,
)

NO_CONCEPTS_MESSAGE = (
    "There is nothing to practice yet: no valid concepts exist.\n"
    "On the data page, add fields, field columns, concepts and their facts, "
    "then come back here."
)

RESULT_COLORS = {"correct": "#1b5e20", "wrong": "#b71c1c"}


class QuestioningUIComponent(ttk.Frame):
    """The main UI component for the ask-answer-eval-repeat loop of the program.

    Shows the user a question given by the `QuestionController` and the required
    interface to respond to that question. Once the user's answer has been input, it
    provides the answer to the `QuestionController` for processing, then displays the
    correct answer.
    """

    def __init__(
        self,
        master: tk.Misc | None = None,
        *,
        question_controller: QuestionController,
        on_go_to_data: Callable[[], None] | None = None,
    ) -> None:
        """Create a Questioning UI Component.

        Args:
            master: The parent widget.
            question_controller: The controller that picks questions and marks
                answers.
            on_go_to_data: Called by the "Go to the data page" button, which is
                shown when there is nothing to ask about.

        """
        super().__init__(master, padding=24)
        self._question_controller = question_controller
        self._on_go_to_data = on_go_to_data

        self._question: Question | None = None
        self._asked_count = 0
        self._answered = False
        self._no_concepts = False

        self._question_var = tk.StringVar()
        self._answer_var = tk.StringVar()
        self._feedback_var = tk.StringVar()

        self._build_widgets()

    # Layout

    def _build_widgets(self) -> None:
        """Lay out the question, the answer box, and the feedback line."""
        self.columnconfigure(0, weight=1)

        ttk.Label(
            self,
            text="Question",
            font=("TkDefaultFont", 10, "bold"),
            foreground="#555",
        ).grid(row=0, column=0, sticky="w")

        self._question_label = ttk.Label(
            self,
            textvariable=self._question_var,
            wraplength=760,
            justify="left",
            font=("TkDefaultFont", 16),
        )
        self._question_label.grid(row=1, column=0, sticky="ew", pady=(6, 18))
        self._question_label.bind("<Configure>", self._on_resize)

        answer_bar = ttk.Frame(self)
        answer_bar.grid(row=2, column=0, sticky="ew")
        self._answer_entry = ttk.Entry(
            answer_bar,
            textvariable=self._answer_var,
            width=44,
            font=("TkDefaultFont", 13),
        )
        self._answer_entry.pack(side="left")
        self._answer_entry.bind("<Return>", self._on_submit)
        self._submit_button = ttk.Button(
            answer_bar, text="Submit", command=self.submit_answer
        )
        self._submit_button.pack(side="left", padx=(8, 0))

        self._feedback_label = ttk.Label(
            self,
            textvariable=self._feedback_var,
            wraplength=760,
            justify="left",
            font=("TkDefaultFont", 12),
        )
        self._feedback_label.grid(row=3, column=0, sticky="ew", pady=(16, 0))

        self._next_button = ttk.Button(
            self, text="Next question", command=self.show_next_question
        )
        self._next_button.grid(row=4, column=0, sticky="w", pady=(16, 0))
        self._next_button.grid_remove()

        self._no_concepts_frame = ttk.Frame(self)
        self._no_concepts_frame.grid(row=5, column=0, sticky="ew", pady=(24, 0))
        ttk.Label(
            self._no_concepts_frame,
            text=NO_CONCEPTS_MESSAGE,
            wraplength=760,
            justify="left",
            font=("TkDefaultFont", 12),
        ).pack(anchor="w")
        self._go_to_data_button = ttk.Button(
            self._no_concepts_frame,
            text="Go to the data page",
            command=self._go_to_data,
        )
        self._go_to_data_button.pack(anchor="w", pady=(12, 0))
        self._no_concepts_frame.grid_remove()

    def _on_resize(self, event: tk.Event) -> None:
        """Keep the text wrapped to the width of the page."""
        width = max(320, event.width - 16)
        self._question_label.configure(wraplength=width)
        self._feedback_label.configure(wraplength=width)

    # Asking

    def ensure_question(self) -> None:
        """Ask for a question unless one is already on screen."""
        if self._no_concepts:
            self.refresh()
        elif self._question is None:
            self.show_next_question()

    def refresh(self) -> None:
        """Pick up data changes by asking for a fresh question."""
        self._question = None
        self.show_next_question()

    def notify_data_changed(self) -> None:
        """Remember that the data changed, so the next question uses it."""
        self._question = None
        self._no_concepts = False

    def show_next_question(self) -> None:
        """Ask the controller for the next question and display it."""
        question = None
        text = None
        for _ in range(3):
            try:
                question = self._question_controller.select_next_question()
                text = self._question_controller.get_question_text(question)
                break
            except NoValidConceptsError:
                self._show_no_concepts_message()
                return
            except LanguageModelError:
                continue
        if question is None or text is None:
            print("Uh oh")
            tk.messagebox.showinfo(  # ty: ignore[possibly-missing-submodule]
                "Model could not generate a question.",
                "The model could not generate a question, given 2 attempts on 3 "
                "different questions each. For lack of a better solution, the program "
                "will crash now.",
            )
            raise RuntimeError()

        self._question = question
        self._asked_count += 1
        self._answered = False
        self._no_concepts = False

        self._no_concepts_frame.grid_remove()
        self._question_var.set(text)
        self._answer_var.set("")
        self._feedback_var.set("")
        self._feedback_label.configure(foreground="#000")
        self._answer_entry.state(["!disabled"])
        self._submit_button.state(["!disabled"])
        self._next_button.grid_remove()
        self._answer_entry.focus_set()

    def _show_no_concepts_message(self) -> None:
        """Replace the question with the explanation and a way to fix it."""
        self._question = None
        self._answered = False
        self._no_concepts = True
        self._question_var.set("")
        self._feedback_var.set("")
        self._answer_entry.state(["disabled"])
        self._submit_button.state(["disabled"])
        self._next_button.grid_remove()
        self._no_concepts_frame.grid()

    def _go_to_data(self) -> None:
        """Leave for the data page, if the app gave this component a way to."""
        if self._on_go_to_data is not None:
            self._on_go_to_data()

    # Answering

    def submit_answer(self) -> None:
        """Send the typed answer to the controller and show what it said."""
        if self._question is None or self._answered:
            return
        answer = ShortAnswerAnswer(self._question, self._answer_var.get())
        result = None
        for _ in range(3):
            try:
                result = self._question_controller.accept_question_answer(answer)
                break
            except NoValidConceptsError:
                self._show_no_concepts_message()
                return
            except LanguageModelError:
                continue
        if result is None:
            print("Uh oh")
            tk.messagebox.showinfo(  # ty: ignore[possibly-missing-submodule]
                "Model could not grade your answer.",
                "The model could not grade your answer given 3 tries. "
                "For lack of a better solution, the program will crash now.",
            )
            raise RuntimeError()

        self._answered = True
        if result.is_correct:
            self._feedback_var.set("Correct!")
            self._feedback_label.configure(foreground=RESULT_COLORS["correct"])
        else:
            self._feedback_var.set(f"Not quite. The answer is: {result.correct_answer}")
            self._feedback_label.configure(foreground=RESULT_COLORS["wrong"])
        if result.explanation:
            self._feedback_var.set(f"{self._feedback_var.get()}\n{result.explanation}")

        self._answer_entry.state(["disabled"])
        self._submit_button.state(["disabled"])
        self._next_button.grid()
        self._next_button.focus_set()

    def _on_submit(self, _event: tk.Event) -> str:
        """Submit the answer when Enter is pressed in the answer box."""
        self.submit_answer()
        return "break"

    # Reading state

    @property
    def answered(self) -> bool:
        """Whether the shown question has been answered."""
        return self._answered

    @property
    def has_concepts(self) -> bool:
        """Whether the controller had a question to ask."""
        return not self._no_concepts
