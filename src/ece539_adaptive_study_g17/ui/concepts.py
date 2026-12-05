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
"""UI elements for the management of concepts by the user."""

import contextlib
import tkinter as tk
from collections.abc import Callable
from tkinter import messagebox, simpledialog, ttk

from sqlalchemy.exc import IntegrityError

from ece539_adaptive_study_g17.database.concept import Concept
from ece539_adaptive_study_g17.database.database_controller import DatabaseController
from ece539_adaptive_study_g17.database.field import Field, FieldColumn
from ece539_adaptive_study_g17.ui.column_editor import FieldColumnDialog
from ece539_adaptive_study_g17.ui.common import (
    DATA_TYPE_LABELS,
    SELECTABLE_DATA_TYPES,
    WARNING_SYMBOL,
    CellIssue,
    ColumnDraft,
    concept_issues,
    fact_text,
    find_fact,
    is_blank,
    normalize_value,
)

# Shown in the field selector in place of a field's name, to make a new field.
NEW_FIELD_LABEL = "<New field...>"

# What a database write can get wrong that the user should simply be told about.
_WRITE_ERRORS = (ValueError, IntegrityError)


class ConceptManagementUIComponent(ttk.Frame):
    """Main UI element for the management of concepts by the user.

    It is able to:
    - Create, view, update, and delete fields;
    - Add and remove field columns;
    - Add and remove concepts;
    - Edit (including possible removal) of facts in concepts.

    The concepts of the shown field are laid out like a small spreadsheet: one
    row per concept, one column per field column. Cells are edited in place and
    saved as soon as an edit is confirmed. A concept that could not be asked
    about is marked with a warning sign, both on the row and on the cells that
    caused the problem.
    """

    def __init__(
        self,
        master: tk.Misc | None = None,
        *,
        database_controller: DatabaseController,
        on_data_changed: Callable[[], None] | None = None,
    ) -> None:
        """Create a concept management UI component.

        Args:
            master: The parent widget.
            database_controller: The controller holding the user's data.
            on_data_changed: Called after every change, so the questioning page
                can pick up facts and concepts it did not know about.

        """
        super().__init__(master, padding=8)
        self._database_controller = database_controller
        self._on_data_changed = on_data_changed

        self._fields: list[Field] = []
        self._field: Field | None = None
        self._columns: list[FieldColumn] = []
        self._concepts: list[Concept] = []

        self._cell_editor: ttk.Entry | None = None
        self._editing: tuple[int, int] | None = None
        self._saving_cell = False

        self._build_widgets()
        self.reload()

    # Layout

    def _build_widgets(self) -> None:
        """Lay out the toolbars, the grid of concepts, and the status line."""
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        field_bar = ttk.Frame(self)
        field_bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))

        ttk.Label(field_bar, text="Field:").pack(side="left")
        self._field_selector = ttk.Combobox(
            field_bar, state="readonly", width=26, values=[NEW_FIELD_LABEL]
        )
        self._field_selector.pack(side="left", padx=(4, 12))
        self._field_selector.bind(
            "<<ComboboxSelected>>", self._on_field_selector_changed
        )

        ttk.Label(field_bar, text="Name:").pack(side="left")
        self._field_name_var = tk.StringVar()
        self._field_name_entry = ttk.Entry(
            field_bar, textvariable=self._field_name_var, width=26
        )
        self._field_name_entry.pack(side="left", padx=(4, 12))
        self._field_name_entry.bind("<Return>", self._on_field_name_committed)
        self._field_name_entry.bind("<FocusOut>", self._on_field_name_committed)

        column_bar = ttk.Frame(self)
        column_bar.grid(row=1, column=0, sticky="ew", pady=(0, 4))

        ttk.Label(column_bar, text="Column:").pack(side="left")
        self._column_selector = ttk.Combobox(
            column_bar, state="readonly", width=24, values=[]
        )
        self._column_selector.pack(side="left", padx=(4, 8))

        self._add_column_button = ttk.Button(
            column_bar, text="Add column", command=self._on_add_column
        )
        self._add_column_button.pack(side="left")
        self._edit_column_button = ttk.Button(
            column_bar, text="Edit column", command=self._on_edit_column
        )
        self._edit_column_button.pack(side="left", padx=(4, 0))
        self._delete_column_button = ttk.Button(
            column_bar, text="Delete column", command=self._on_delete_column
        )
        self._delete_column_button.pack(side="left", padx=(4, 16))

        self._add_concept_button = ttk.Button(
            column_bar, text="Add concept", command=self._on_add_concept
        )
        self._add_concept_button.pack(side="left")
        self._delete_concept_button = ttk.Button(
            column_bar, text="Delete concept", command=self._on_delete_concept
        )
        self._delete_concept_button.pack(side="left", padx=(4, 0))

        table = ttk.Frame(self)
        table.grid(row=2, column=0, sticky="nsew")
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)

        self._tree = ttk.Treeview(
            table, columns=(), show="headings", selectmode="browse", height=18
        )
        self._tree.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(table, orient="vertical", command=self._tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self._tree.configure(yscrollcommand=scrollbar.set)
        self._tree.tag_configure("invalid", background="#fbe3e3")
        self._tree.bind("<Double-Button-1>", self._on_double_click)

        self._status_var = tk.StringVar()
        ttk.Label(self, textvariable=self._status_var, foreground="#555").grid(
            row=3, column=0, sticky="w", pady=(6, 0)
        )

    # Loading

    def reload(self) -> None:
        """Reload the fields from the database and show one of them."""
        self._fields = list(self._database_controller.get_fields())

        shown = None
        if self._field is not None:
            shown = next(
                (field for field in self._fields if field.id == self._field.id), None
            )
        if shown is None and self._fields:
            shown = self._fields[0]
        self._field = shown

        self._field_selector["values"] = [NEW_FIELD_LABEL] + [
            field.name for field in self._fields
        ]
        self._field_selector.set(
            NEW_FIELD_LABEL if self._field is None else self._field.name
        )
        self._field_name_var.set("" if self._field is None else self._field.name)
        self._field_name_entry.state(["disabled"] if self._field is None else [])

        self._refresh_table()

    def _refresh_table(self) -> None:
        """Rebuild the grid from the shown field's columns and concepts."""
        self._cancel_cell_edit()
        if self._field is None:
            self._columns = []
            self._concepts = []
        else:
            self._columns = sorted(
                self._field.field_columns, key=lambda column: column.id
            )
            self._concepts = list(
                self._database_controller.get_concepts_for_field(self._field.id)
            )
        names = [column.name for column in self._columns]
        self._column_selector["values"] = names
        if self._column_selector.get() not in names:
            self._column_selector.set(names[0] if names else "")
        self._render_table()
        self._update_button_states()

    def _render_table(self) -> None:
        """Redraw every row of the grid, marking the concepts with issues."""
        self._tree.delete(*self._tree.get_children())
        self._tree["columns"] = ["status"] + [
            str(column.id) for column in self._columns
        ]
        self._tree.heading("status", text="")
        self._tree.column("status", width=28, anchor="center", stretch=False)
        for column in self._columns:
            self._tree.heading(str(column.id), text=_column_heading(column))
            self._tree.column(str(column.id), width=150, anchor="w")

        for concept in self._concepts:
            issues = self.issues_for(concept)
            bad_columns = {issue.field_column_id for issue in issues}
            cells = [WARNING_SYMBOL if issues else ""]
            for column in self._columns:
                text = fact_text(concept, column) or ""
                if column.id in bad_columns:
                    text = f"{WARNING_SYMBOL} {text}".strip()
                cells.append(text)
            self._tree.insert(
                "",
                "end",
                iid=str(concept.id),
                values=cells,
                tags=("invalid",) if issues else (),
            )

    def _update_button_states(self) -> None:
        """Enable only the actions that make sense for the current data."""
        has_field = self._field is not None
        has_column = bool(self._columns)
        self._add_column_button.state(["!disabled"] if has_field else ["disabled"])
        self._edit_column_button.state(["!disabled"] if has_column else ["disabled"])
        self._delete_column_button.state(["!disabled"] if has_column else ["disabled"])
        self._add_concept_button.state(
            ["!disabled"] if has_field and has_column else ["disabled"]
        )
        self._delete_concept_button.state(
            ["!disabled"] if self._concepts else ["disabled"]
        )

    # Reading state

    @property
    def field(self) -> Field | None:
        """The field currently being edited."""
        return self._field

    @property
    def columns(self) -> list[FieldColumn]:
        """The shown field's columns, in display order."""
        return list(self._columns)

    @property
    def concepts(self) -> list[Concept]:
        """The shown field's concepts, one per row."""
        return list(self._concepts)

    def issues_for(self, concept: Concept) -> list[CellIssue]:
        """Return what stops a concept from being asked about."""
        return concept_issues(concept, self._columns, self._concepts)

    def _concept_by_id(self, concept_id: int) -> Concept:
        for concept in self._concepts:
            if concept.id == concept_id:
                return concept
        msg = f"There is no concept {concept_id} in this field."
        raise ValueError(msg)

    def _column_by_id(self, field_column_id: int) -> FieldColumn:
        for column in self._columns:
            if column.id == field_column_id:
                return column
        msg = f"There is no column {field_column_id} in this field."
        raise ValueError(msg)

    # Fields

    def create_field(self, name: str) -> Field:
        """Create a field, show it, and return it.

        Raises:
            ValueError: If the name is blank.

        """
        cleaned = name.strip()
        if cleaned == "":
            msg = "A field needs a name."
            raise ValueError(msg)
        field = self._database_controller.create_field(cleaned)
        self._field = field
        self.reload()
        self._notify_data_changed()
        self._set_status(f"Created the field {cleaned}.")
        return field

    def show_field(self, field_id: int) -> None:
        """Show a field by its id, if it exists."""
        field = next(
            (candidate for candidate in self._fields if candidate.id == field_id), None
        )
        if field is None:
            msg = f"There is no field {field_id}."
            raise ValueError(msg)
        self._field = field
        self._field_name_var.set(field.name)
        self._field_selector.set(field.name)
        self._refresh_table()

    def rename_field(self, name: str) -> None:
        """Rename the shown field.

        Raises:
            ValueError: If no field is shown or the new name is blank.

        """
        if self._field is None:
            msg = "There is no field to rename."
            raise ValueError(msg)
        cleaned = name.strip()
        if cleaned == "":
            msg = "A field needs a name."
            raise ValueError(msg)
        if cleaned == self._field.name:
            return
        self._database_controller.rename_field(self._field.id, cleaned)
        self.reload()
        self._notify_data_changed()
        self._set_status(f"Renamed the field to {cleaned}.")

    # Field columns

    def create_column(self, draft: ColumnDraft) -> FieldColumn:
        """Add a column to the shown field and return it.

        Raises:
            ValueError: If no field is shown, the name is blank or already
                taken, or the data type cannot be asked about.

        """
        if self._field is None:
            msg = "Create or select a field first."
            raise ValueError(msg)
        cleaned = draft.name.strip()
        if cleaned == "":
            msg = "A column needs a name."
            raise ValueError(msg)
        if any(column.name == cleaned for column in self._columns):
            msg = f"{cleaned} is already a column of this field."
            raise ValueError(msg)
        if draft.data_type not in SELECTABLE_DATA_TYPES:
            msg = "Only numeric, text, and true/false columns can be practiced."
            raise ValueError(msg)
        column = self._database_controller.create_field_column(
            self._field.id,
            cleaned,
            draft.data_type,
            enforce_uniqueness=draft.enforce_uniqueness,
            required=draft.required,
        )
        self.reload()
        self._column_selector.set(column.name)
        self._notify_data_changed()
        self._set_status(f"Added the column {cleaned}.")
        return column

    def update_column(self, field_column_id: int, draft: ColumnDraft) -> FieldColumn:
        """Change the name, type, or rules of a column.

        Raises:
            ValueError: If the column does not exist, the name is blank or
                taken by another column, or the data type is unsupported.

        """
        column = self._column_by_id(field_column_id)
        cleaned = draft.name.strip()
        if cleaned == "":
            msg = "A column needs a name."
            raise ValueError(msg)
        if any(
            other.name == cleaned
            for other in self._columns
            if other.id != field_column_id
        ):
            msg = f"{cleaned} is already a column of this field."
            raise ValueError(msg)
        if draft.data_type not in SELECTABLE_DATA_TYPES:
            msg = "Only numeric, text, and true/false columns can be practiced."
            raise ValueError(msg)
        self._database_controller.update_field_column(
            column.id,
            name=cleaned,
            data_type=draft.data_type,
            enforce_uniqueness=draft.enforce_uniqueness,
            required=draft.required,
        )
        self.reload()
        self._column_selector.set(cleaned)
        self._notify_data_changed()
        self._set_status(f"Updated the column {cleaned}.")
        return column

    def delete_column(self, field_column_id: int) -> None:
        """Delete a column and the values stored in it."""
        column = self._column_by_id(field_column_id)
        self._database_controller.delete_field_column(column.id)
        self.reload()
        self._notify_data_changed()
        self._set_status(f"Deleted the column {column.name}.")

    # Concepts and facts

    def create_concept(self) -> Concept:
        """Add an empty concept to the shown field and return it.

        Raises:
            ValueError: If no field is shown or the field has no columns.

        """
        if self._field is None:
            msg = "Create or select a field first."
            raise ValueError(msg)
        if not self._columns:
            msg = "Add a column before adding concepts."
            raise ValueError(msg)
        concept = self._database_controller.create_concept(self._field.id)
        self._refresh_table()
        if self._tree.exists(str(concept.id)):
            self._tree.selection_set(str(concept.id))
            self._tree.see(str(concept.id))
        self._notify_data_changed()
        self._set_status("Added a concept.")
        return concept

    def delete_concept(self, concept_id: int) -> None:
        """Delete a concept and everything stored in it."""
        concept = self._concept_by_id(concept_id)
        self._database_controller.delete_concept(concept.id)
        self._refresh_table()
        self._notify_data_changed()
        self._set_status("Deleted a concept.")

    def set_fact_value(self, concept_id: int, field_column_id: int, text: str) -> None:
        """Save a cell, checking the value fits the column before writing it.

        An emptied cell deletes the fact. The change is written immediately.

        Raises:
            ValueError: If the value does not fit the column's data type.

        """
        column = self._column_by_id(field_column_id)
        concept = self._concept_by_id(concept_id)
        fact = find_fact(concept, column.id)

        if is_blank(text):
            if fact is not None:
                self._database_controller.delete_fact(concept.id, column.id)
                self._refresh_table()
                self._notify_data_changed()
                self._set_status(f"Cleared {column.name}.")
            return

        value = normalize_value(column.data_type, text)
        if fact is None:
            self._database_controller.create_fact(concept.id, column.id, value, None)
        else:
            self._database_controller.update_fact(concept.id, column.id, value, None)
        self._refresh_table()
        self._notify_data_changed()
        self._set_status(f"Saved {column.name}.")

    # In-place cell editing

    def begin_cell_edit(self, concept_id: int, field_column_id: int) -> ttk.Entry:
        """Open an editor over a cell and return it.

        Raises:
            ValueError: If the cell is not on screen.

        """
        self._cancel_cell_edit()
        concept = self._concept_by_id(concept_id)
        column = self._column_by_id(field_column_id)
        box = self._tree.bbox(str(concept.id), str(column.id))
        if not box:
            msg = "That cell is not on screen."
            raise ValueError(msg)
        x, y, width, height = box

        editor = ttk.Entry(self._tree)
        editor.insert(0, fact_text(concept, column) or "")
        editor.select_range(0, "end")
        editor.place(x=x, y=y, width=width, height=height)
        editor.focus_set()
        editor.bind("<Return>", self._on_cell_confirmed)
        editor.bind("<KP_Enter>", self._on_cell_confirmed)
        editor.bind("<Tab>", self._on_cell_tabbed)
        editor.bind("<Escape>", self._on_cell_cancelled)
        editor.bind("<FocusOut>", self._on_cell_confirmed)

        self._cell_editor = editor
        self._editing = (concept.id, column.id)
        return editor

    def _commit_cell_edit(self) -> None:
        """Save what was typed into the open cell editor."""
        if self._cell_editor is None or self._editing is None or self._saving_cell:
            return
        self._saving_cell = True
        try:
            concept_id, column_id = self._editing
            text = self._cell_editor.get()
            try:
                self.set_fact_value(concept_id, column_id, text)
            except _WRITE_ERRORS as error:
                self._set_status(str(error))
                self._cell_editor.focus_set()
                return
            self._cancel_cell_edit()
        finally:
            self._saving_cell = False

    def _cancel_cell_edit(self) -> None:
        """Close the open cell editor without saving."""
        if self._cell_editor is not None:
            self._cell_editor.place_forget()
            self._cell_editor.destroy()
        self._cell_editor = None
        self._editing = None

    def _cell_at(self, event: tk.Event) -> tuple[int, int] | None:
        """Return the concept and column ids of the cell under a pointer event."""
        row_id = self._tree.identify_row(event.y)
        column_ref = self._tree.identify_column(event.x)
        if not row_id or not column_ref:
            return None
        index = int(column_ref.lstrip("#")) - 1
        tree_columns = list(self._tree["columns"])
        if index <= 0 or index >= len(tree_columns):
            return None
        return int(row_id), int(tree_columns[index])

    # Event handlers

    def _on_field_selector_changed(self, _event: tk.Event) -> None:
        """Show the chosen field, or ask for the name of a new one."""
        name = self._field_selector.get()
        if name == NEW_FIELD_LABEL:
            self._ask_for_new_field()
            return
        field = next(
            (candidate for candidate in self._fields if candidate.name == name), None
        )
        if field is not None:
            self.show_field(field.id)
            self._set_status(f"Showing {field.name}.")

    def _on_field_name_committed(self, _event: tk.Event) -> None:
        """Save the field name as soon as the user leaves the name box."""
        if self._field is None:
            return
        try:
            self.rename_field(self._field_name_var.get())
        except _WRITE_ERRORS as error:
            self._set_status(str(error))
            self._field_name_var.set(self._field.name)

    def _ask_for_new_field(self) -> None:
        """Ask for a name and create a field with it."""
        name = simpledialog.askstring(
            "New field", "Name of the new field:", parent=self
        )
        if name is None:
            self._field_selector.set(
                NEW_FIELD_LABEL if self._field is None else self._field.name
            )
            return
        try:
            self.create_field(name)
        except _WRITE_ERRORS as error:
            self._set_status(str(error))

    def _selected_column(self) -> FieldColumn | None:
        """Return the column chosen in the column selector, if any."""
        name = self._column_selector.get()
        return next((column for column in self._columns if column.name == name), None)

    def _on_add_column(self) -> None:
        """Open the column dialog and add the column it describes."""
        if self._field is None:
            self._set_status("Create or select a field first.")
            return
        dialog = FieldColumnDialog(self)
        if dialog.draft is None:
            return
        try:
            self.create_column(dialog.draft)
        except _WRITE_ERRORS as error:
            self._set_status(str(error))

    def _on_edit_column(self) -> None:
        """Open the column dialog on the chosen column and save its changes."""
        column = self._selected_column()
        if column is None:
            self._set_status("Choose a column to edit first.")
            return
        dialog = FieldColumnDialog(self, column=column)
        if dialog.draft is None:
            return
        try:
            self.update_column(column.id, dialog.draft)
        except _WRITE_ERRORS as error:
            self._set_status(str(error))

    def _on_delete_column(self) -> None:
        """Delete the chosen column once the user confirms."""
        column = self._selected_column()
        if column is None:
            self._set_status("Choose a column to delete first.")
            return
        if not messagebox.askyesno(
            "Delete column",
            f"Delete {column.name} and every value in it?",
            parent=self,
        ):
            return
        try:
            self.delete_column(column.id)
        except _WRITE_ERRORS as error:
            self._set_status(str(error))

    def _on_add_concept(self) -> None:
        """Add an empty concept and start editing its first cell."""
        try:
            concept = self.create_concept()
        except _WRITE_ERRORS as error:
            self._set_status(str(error))
            return
        if self._columns and self._tree.exists(str(concept.id)):
            self.begin_cell_edit(concept.id, self._columns[0].id)

    def _on_delete_concept(self) -> None:
        """Delete the selected concept."""
        selection = self._tree.selection()
        if not selection:
            self._set_status("Select a concept to delete first.")
            return
        try:
            self.delete_concept(int(selection[0]))
        except _WRITE_ERRORS as error:
            self._set_status(str(error))

    def _on_double_click(self, event: tk.Event) -> None:
        """Open an editor over the double-clicked cell."""
        cell = self._cell_at(event)
        if cell is None:
            return
        try:
            self.begin_cell_edit(*cell)
        except ValueError as error:
            self._set_status(str(error))

    def _on_cell_confirmed(self, _event: tk.Event) -> str:
        """Save the cell and keep focus where the edit left it."""
        self._commit_cell_edit()
        return "break"

    def _on_cell_tabbed(self, _event: tk.Event) -> str:
        """Save the cell and move on to the next column of the same concept."""
        editing = self._editing
        self._commit_cell_edit()
        if editing is None or self._cell_editor is not None:
            return "break"
        concept_id, column_id = editing
        index = next(
            (
                position
                for position, column in enumerate(self._columns)
                if column.id == column_id
            ),
            None,
        )
        if index is None or index + 1 >= len(self._columns):
            return "break"
        with contextlib.suppress(ValueError):
            self.begin_cell_edit(concept_id, self._columns[index + 1].id)
        return "break"

    def _on_cell_cancelled(self, _event: tk.Event) -> None:
        """Close the open cell editor, dropping the edit."""
        self._cancel_cell_edit()

    # Helpers

    def _set_status(self, message: str) -> None:
        """Show a short message about what just happened."""
        self._status_var.set(message)

    def _notify_data_changed(self) -> None:
        """Tell the rest of the app that the stored data changed."""
        if self._on_data_changed is not None:
            self._on_data_changed()


def _column_heading(column: FieldColumn) -> str:
    """Return the header text of a column: its name, type, and rules."""
    label = DATA_TYPE_LABELS.get(column.data_type, column.data_type.name)
    heading = f"{column.name} [{label}]"
    if column.required:
        heading += " *"
    if column.enforce_uniqueness:
        heading += " (unique)"
    return heading
