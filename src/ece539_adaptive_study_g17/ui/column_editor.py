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
"""The dialog that creates and changes the settings of a field column."""

import tkinter as tk
from tkinter import simpledialog, ttk

from ece539_adaptive_study_g17.database.field import DataType, FieldColumn
from ece539_adaptive_study_g17.ui.common import (
    COLUMN_TYPE_BY_LABEL,
    DATA_TYPE_LABELS,
    SELECTABLE_DATA_TYPES,
    ColumnDraft,
)


class FieldColumnDialog(simpledialog.Dialog):
    """Ask for the name, data type, and rules of a field column.

    After the dialog closes, `draft` holds what the user chose, or `None` if the
    user cancelled. Image columns are not offered: only numeric, text, and
    true/false values can be asked about.
    """

    draft: ColumnDraft | None

    def __init__(self, parent: tk.Misc, *, column: FieldColumn | None = None) -> None:
        """Open the dialog, blank for a new column or filled for an existing one.

        Args:
            parent: The window the dialog belongs to.
            column: The column to change, or None to make a new one.

        """
        self.draft = None
        self._column = column
        super().__init__(
            parent, title="New column" if column is None else f"Edit {column.name}"
        )

    def body(self, master: tk.Misc) -> tk.Widget:
        """Lay out the form and return the widget that starts with focus."""
        ttk.Label(master, text="Name").grid(row=0, column=0, sticky="w", pady=2)
        self._name_var = tk.StringVar(
            value="" if self._column is None else self._column.name
        )
        self._name_entry = ttk.Entry(master, textvariable=self._name_var, width=28)
        self._name_entry.grid(row=0, column=1, sticky="ew", pady=2)

        ttk.Label(master, text="Data type").grid(row=1, column=0, sticky="w", pady=2)
        self._type_var = tk.StringVar(
            value=DATA_TYPE_LABELS[
                DataType.Text if self._column is None else self._column.data_type
            ]
        )
        self._type_selector = ttk.Combobox(
            master,
            textvariable=self._type_var,
            state="readonly",
            values=[DATA_TYPE_LABELS[data_type] for data_type in SELECTABLE_DATA_TYPES],
        )
        self._type_selector.grid(row=1, column=1, sticky="ew", pady=2)

        self._required_var = tk.BooleanVar(
            value=False if self._column is None else self._column.required
        )
        ttk.Checkbutton(
            master,
            text="Required (a concept needs a value here)",
            variable=self._required_var,
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=2)

        self._unique_var = tk.BooleanVar(
            value=False if self._column is None else self._column.enforce_uniqueness
        )
        ttk.Checkbutton(
            master,
            text="Unique (no two concepts share a value here)",
            variable=self._unique_var,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=2)

        master.columnconfigure(1, weight=1)
        return self._name_entry

    def validate(self) -> bool:
        """Refuse a column without a name, saying so in the window title bar."""
        if self._name_var.get().strip() == "":
            self._name_entry.focus_set()
            self.title("A column needs a name")
            return False
        return True

    def apply(self) -> None:
        """Turn the filled-in form into a `ColumnDraft`."""
        self.draft = ColumnDraft(
            name=self._name_var.get().strip(),
            data_type=COLUMN_TYPE_BY_LABEL[self._type_var.get()],
            enforce_uniqueness=self._unique_var.get(),
            required=self._required_var.get(),
        )
