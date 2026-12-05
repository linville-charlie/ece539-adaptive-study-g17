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
"""Fixtures shared by the tests."""

from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import tkinter as tk


@pytest.fixture
def requires_display() -> None:
    """Skip the test when tkinter cannot open a window.

    Tests that build their own root window instead of using `root` still need
    this, so that a run without a display skips them rather than erroring.
    """
    tkinter = pytest.importorskip("tkinter")
    try:
        window = tkinter.Tk()
    except tkinter.TclError as error:
        pytest.skip(f"no display for tkinter: {error}")
    window.destroy()


@pytest.fixture
def root(requires_display: None) -> Iterator[tk.Tk]:
    """Give the test a hidden window, skipping the test without a display."""
    tkinter = pytest.importorskip("tkinter")
    window = tkinter.Tk()
    window.withdraw()
    try:
        yield window
    finally:
        window.destroy()
