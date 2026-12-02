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
"""Check the value rules the data page applies to concepts and facts."""

import pytest
from ui_helpers import make_column, make_concept, put_fact

from ece539_adaptive_study_g17.database.field import DataType
from ece539_adaptive_study_g17.ui.common import (
    DATA_TYPE_LABELS,
    SELECTABLE_DATA_TYPES,
    ColumnDraft,
    concept_issues,
    fact_text,
    find_fact,
    is_blank,
    normalize_value,
    parse_boolean,
)

# Blanks


@pytest.mark.parametrize("text", [None, "", "   ", "\t\n"])
def test_blank_values_are_blank(text: str | None) -> None:
    assert is_blank(text)


def test_text_with_content_is_not_blank() -> None:
    assert not is_blank(" Madison ")


# Booleans


@pytest.mark.parametrize("text", ["true", "True", "T", "yes", "Y", "1"])
def test_true_words_read_as_true(text: str) -> None:
    assert parse_boolean(text)


@pytest.mark.parametrize("text", ["false", "False", "f", "no", "N", "0"])
def test_false_words_read_as_false(text: str) -> None:
    assert not parse_boolean(text)


def test_other_words_are_not_booleans() -> None:
    with pytest.raises(ValueError, match="not true or false"):
        parse_boolean("maybe")


# Stored forms


def test_numeric_values_keep_their_digits() -> None:
    assert normalize_value(DataType.Numeric, " 1.50 ") == "1.50"


def test_numeric_values_must_be_numbers() -> None:
    with pytest.raises(ValueError, match="is not a number"):
        normalize_value(DataType.Numeric, "twelve")


def test_text_values_are_trimmed() -> None:
    assert normalize_value(DataType.Text, "  Madison \n") == "Madison"


def test_boolean_values_are_stored_as_true_and_false() -> None:
    assert normalize_value(DataType.Boolean, "yes") == "True"
    assert normalize_value(DataType.Boolean, "0") == "False"


def test_image_columns_are_refused() -> None:
    with pytest.raises(ValueError, match="not supported"):
        normalize_value(DataType.Image, "picture")


def test_only_practicable_data_types_are_offered() -> None:
    assert DataType.Image not in SELECTABLE_DATA_TYPES
    assert DataType.Image not in DATA_TYPE_LABELS
    assert set(SELECTABLE_DATA_TYPES) == set(DATA_TYPE_LABELS)


def test_column_draft_defaults_to_optional_and_repeatable() -> None:
    draft = ColumnDraft(name="Capital", data_type=DataType.Text)

    assert (draft.enforce_uniqueness, draft.required) == (False, False)


# Reading facts


def test_find_fact_returns_the_fact_of_that_column() -> None:
    column = make_column(10)
    concept = make_concept(100)
    put_fact(concept, column, "Wisconsin")

    assert find_fact(concept, column.id) is concept.facts[0]


def test_find_fact_returns_none_for_an_empty_cell() -> None:
    concept = make_concept(100)

    assert find_fact(concept, 10) is None


def test_fact_text_reads_the_stored_text() -> None:
    column = make_column(10)
    concept = make_concept(100)
    put_fact(concept, column, "Wisconsin")

    assert fact_text(concept, column) == "Wisconsin"


# Concept issues


def test_a_complete_concept_has_no_issues() -> None:
    state = make_column(10, "State", required=True)
    capital = make_column(11, "Capital")
    concept = make_concept(100)
    put_fact(concept, state, "Wisconsin")
    put_fact(concept, capital, "Madison")

    assert concept_issues(concept, [state, capital], [concept]) == []


def test_a_required_column_left_empty_is_an_issue() -> None:
    state = make_column(10, "State", required=True)

    issues = concept_issues(make_concept(100), [state])

    assert [issue.field_column_id for issue in issues] == [10]
    assert "State needs a value" in issues[0].message


def test_an_optional_column_may_stay_empty() -> None:
    assert concept_issues(make_concept(100), [make_column(11, "Capital")]) == []


def test_a_required_column_holding_blanks_is_an_issue() -> None:
    state = make_column(10, "State", required=True)
    concept = make_concept(100)
    put_fact(concept, state, "   ")

    assert concept_issues(concept, [state])


def test_a_value_of_the_wrong_type_is_an_issue() -> None:
    area = make_column(12, "Area", DataType.Numeric)
    concept = make_concept(100)
    put_fact(concept, area, "big")

    issues = concept_issues(concept, [area])

    assert [issue.field_column_id for issue in issues] == [12]
    assert "Area must be a number" in issues[0].message


def test_a_wrong_true_or_false_value_is_an_issue() -> None:
    coastal = make_column(13, "Coastal", DataType.Boolean)
    concept = make_concept(100)
    put_fact(concept, coastal, "sometimes")

    assert concept_issues(concept, [coastal])


def test_a_repeated_value_in_a_unique_column_is_an_issue() -> None:
    state = make_column(10, "State", enforce_uniqueness=True)
    first = make_concept(100)
    second = make_concept(101)
    put_fact(first, state, "wisconsin")
    put_fact(second, state, "wisconsin")

    both = [first, second]

    assert concept_issues(first, [state], both)
    assert concept_issues(second, [state], both)


def test_a_unique_value_held_once_is_not_an_issue() -> None:
    state = make_column(10, "State", enforce_uniqueness=True)
    first = make_concept(100)
    second = make_concept(101)
    put_fact(first, state, "Wisconsin")
    put_fact(second, state, "Minnesota")

    both = [first, second]

    assert concept_issues(first, [state], both) == []
    assert concept_issues(second, [state], both) == []


def test_uniqueness_is_ignored_without_the_other_concepts() -> None:
    state = make_column(10, "State", enforce_uniqueness=True)
    concept = make_concept(100)
    put_fact(concept, state, "Wisconsin")

    assert concept_issues(concept, [state]) == []


def test_a_repeated_value_in_a_repeatable_column_is_not_an_issue() -> None:
    capital = make_column(11, "Capital")
    first = make_concept(100)
    second = make_concept(101)
    put_fact(first, capital, "Springfield")
    put_fact(second, capital, "Springfield")

    assert concept_issues(first, [capital], [first, second]) == []


def test_every_problem_of_a_concept_is_reported() -> None:
    state = make_column(10, "State", required=True)
    area = make_column(12, "Area", DataType.Numeric)
    concept = make_concept(100)
    put_fact(concept, area, "huge")

    issues = concept_issues(concept, [state, area])

    assert [issue.field_column_id for issue in issues] == [10, 12]
