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
"""Main access point for the UI and driver of the program."""

from tkinter import Tk, ttk

from ece539_adaptive_study_g17.database.database_controller import DatabaseController
from ece539_adaptive_study_g17.questions.question_controller import QuestionController
from ece539_adaptive_study_g17.ui.common import COPYRIGHT_TEXT
from ece539_adaptive_study_g17.ui.concepts import ConceptManagementUIComponent
from ece539_adaptive_study_g17.ui.questioning import QuestioningUIComponent

STUDY_PAGE = "study"
DATA_PAGE = "data"


class UIApp(Tk):
    """The base UI application that manages the display of other UI components.

    Two pages share the window: the study page, which asks questions, and the
    data page, which holds the user's fields, columns, concepts, and facts. A
    line of copyright text sits at the bottom of both.
    """

    def __init__(
        self,
        question_controller: QuestionController,
        database_controller: DatabaseController,
    ) -> None:
        """Create the UI manager."""
        super().__init__()
        self.title("Adaptive Study")
        self.geometry("1120x760")
        self.minsize(820, 560)

        self.__question_controller = question_controller
        self.__database_controller = database_controller
        self.__page: str = STUDY_PAGE

        nav = ttk.Frame(self, padding=(10, 8))
        nav.pack(side="top", fill="x")
        self.__study_button = ttk.Button(
            nav, text="Study", command=self.show_study_page
        )
        self.__study_button.pack(side="left")
        self.__data_button = ttk.Button(nav, text="Data", command=self.show_data_page)
        self.__data_button.pack(side="left", padx=(6, 0))

        footer = ttk.Label(
            self,
            text=COPYRIGHT_TEXT,
            font=("TkDefaultFont", 8),
            foreground="#777777",
            anchor="center",
        )
        footer.pack(side="bottom", fill="x", pady=(2, 6))

        self.__container = ttk.Frame(self)
        self.__container.pack(side="top", fill="both", expand=True)
        self.__container.columnconfigure(0, weight=1)
        self.__container.rowconfigure(0, weight=1)

        self.__questioning_component = QuestioningUIComponent(
            self.__container,
            question_controller=question_controller,
            on_go_to_data=self.show_data_page,
        )
        self.__concept_management_component = ConceptManagementUIComponent(
            self.__container,
            database_controller=database_controller,
            on_data_changed=self.__on_data_changed,
        )

        self.show_study_page()

    # Pages

    def show_study_page(self) -> None:
        """Show the study page, asking a question if none is on screen."""
        self.__concept_management_component.grid_remove()
        self.__questioning_component.grid(
            row=0, column=0, sticky="nsew", in_=self.__container
        )
        self.__page = STUDY_PAGE
        self.__questioning_component.ensure_question()

    def show_data_page(self) -> None:
        """Show the data page with the stored fields and concepts."""
        self.__questioning_component.grid_remove()
        self.__concept_management_component.grid(
            row=0, column=0, sticky="nsew", in_=self.__container
        )
        self.__concept_management_component.reload()
        self.__page = DATA_PAGE

    @property
    def page(self) -> str:
        """The name of the page now on screen."""
        return self.__page

    @property
    def questioning_component(self) -> QuestioningUIComponent:
        """The study page."""
        return self.__questioning_component

    @property
    def concept_management_component(self) -> ConceptManagementUIComponent:
        """The data page."""
        return self.__concept_management_component

    def __on_data_changed(self) -> None:
        """Let the study page know the next question should use the new data."""
        self.__questioning_component.notify_data_changed()

    def run(self) -> None:
        """Execute the application."""
        self.mainloop()
