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
# - Ella Wulf
#
# This file header was last modified 2 Dec 2026.
"""Interact with the local sqlite database using `sqlalchemy`."""

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import Engine, delete, event, func, select
from sqlalchemy.orm import Session, selectinload
from sqlalchemy.orm.interfaces import ORMOption
from sqlalchemy.pool import ConnectionPoolEntry

from ece539_adaptive_study_g17.database.attempt import Attempt
from ece539_adaptive_study_g17.database.base_table import _BaseDatabaseTable
from ece539_adaptive_study_g17.database.concept import Concept, ConceptEvaluationData
from ece539_adaptive_study_g17.database.fact import Fact
from ece539_adaptive_study_g17.database.field import DataType, Field, FieldColumn

# Returned objects are used after their session closes, so everything a caller
# may read is loaded up front instead of lazily. A field column's own facts are
# left out since they can hold many images.
_FIELD_COLUMNS_LOAD = selectinload(Field.field_columns).selectinload(FieldColumn.field)
_FIELD_LOAD_OPTIONS: tuple[ORMOption, ...] = (_FIELD_COLUMNS_LOAD,)
_FIELD_COLUMN_LOAD_OPTIONS: tuple[ORMOption, ...] = (
    selectinload(FieldColumn.field).options(_FIELD_COLUMNS_LOAD),
)
_FACT_LOAD_OPTIONS: tuple[ORMOption, ...] = (
    selectinload(Fact.concept),
    selectinload(Fact.field_column),
)
_CONCEPT_LOAD_OPTIONS: tuple[ORMOption, ...] = (
    selectinload(Concept.field).options(_FIELD_COLUMNS_LOAD),
    selectinload(Concept.facts).options(
        selectinload(Fact.concept), selectinload(Fact.field_column)
    ),
    selectinload(Concept.attempts),
)


class DatabaseController:
    """Interact with the local sqlite database using `sqlalchemy`."""

    def __init__(self, engine: Engine) -> None:
        """Create the tables if missing and enforce foreign keys."""
        self._engine = engine
        event.listen(engine, "connect", self._enable_foreign_keys)
        _BaseDatabaseTable.metadata.create_all(engine)

    @staticmethod
    def _enable_foreign_keys(
        dbapi_connection: sqlite3.Connection, _connection_record: ConnectionPoolEntry
    ) -> None:
        """Turn on FK enforcement; SQLite defaults it off, per connection."""
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    @contextmanager
    def _transaction(self) -> Generator[Session]:
        """Open a session that commits on success and rolls back on error.

        Objects keep their loaded values after the commit so they can be returned.
        """
        with Session(self._engine, expire_on_commit=False) as session, session.begin():
            yield session

    def create_field(self, name: str) -> Field:
        """Create and return a field with a given name."""
        with self._transaction() as session:
            field = Field(name=name)
            session.add(field)
            session.flush()
            field_id = field.id
        return self.get_field_by_id(field_id)

    def get_field_by_id(self, field_id: int) -> Field:
        """Get a `Field` by its id."""
        with self._transaction() as session:
            return session.get_one(Field, field_id, options=_FIELD_LOAD_OPTIONS)

    def get_fields(self) -> list[Field]:
        """Return every field, with its columns, ordered by name."""
        with self._transaction() as session:
            return list(
                session.scalars(
                    select(Field).options(_FIELD_COLUMNS_LOAD).order_by(Field.name)
                ).all()
            )

    def rename_field(self, field_id: int, name: str) -> Field:
        """Rename a field and return it."""
        with self._transaction() as session:
            field = session.get_one(Field, field_id)
            field.name = name
        return self.get_field_by_id(field_id)

    def create_field_column(
        self,
        field_id: int,
        name: str,
        data_type: DataType,
        enforce_uniqueness: bool = False,
        required: bool = False,
    ) -> FieldColumn:
        """Create and return a field column with a given name in a field."""
        with self._transaction() as session:
            field_column = FieldColumn(
                field_id=field_id,
                name=name,
                data_type=data_type,
                enforce_uniqueness=enforce_uniqueness,
                required=required,
            )
            session.add(field_column)
            session.flush()
            field_column_id = field_column.id
        return self.get_field_column_by_id(field_column_id)

    def get_field_column_by_id(self, field_column_id: int) -> FieldColumn:
        """Get a `FieldColumn` by its id."""
        with self._transaction() as session:
            return session.get_one(
                FieldColumn, field_column_id, options=_FIELD_COLUMN_LOAD_OPTIONS
            )

    def update_field_column(
        self,
        field_column_id: int,
        *,
        name: str | None = None,
        data_type: DataType | None = None,
        enforce_uniqueness: bool | None = None,
        required: bool | None = None,
    ) -> FieldColumn:
        """Change the settings of a field column and return it.

        Only the settings that are given are changed.
        """
        with self._transaction() as session:
            field_column = session.get_one(FieldColumn, field_column_id)
            if name is not None:
                field_column.name = name
            if data_type is not None:
                field_column.data_type = data_type
            if enforce_uniqueness is not None:
                field_column.enforce_uniqueness = enforce_uniqueness
            if required is not None:
                field_column.required = required
        return self.get_field_column_by_id(field_column_id)

    def delete_field_column(self, field_column_id: int) -> None:
        """Delete a field column and the facts stored in it."""
        with self._transaction() as session:
            session.delete(session.get_one(FieldColumn, field_column_id))

    def create_concept(self, field_id: int) -> Concept:
        """Create a new concept in a field."""
        with self._transaction() as session:
            concept = Concept(field_id=field_id)
            session.add(concept)
            session.flush()
            concept_id = concept.id
        return self.get_concept_by_id(concept_id)

    def count_concepts(self) -> int:
        """Return the number of valid concepts."""
        with self._transaction() as session:
            return session.scalars(
                select(func.count()).select_from(Concept).where(Concept.valid)
            ).one()

    def get_concept_by_id(self, id: int) -> Concept:
        """Return a Concept to for question generation and answer evaluation."""
        with self._transaction() as session:
            return session.get_one(Concept, id, options=_CONCEPT_LOAD_OPTIONS)

    def get_concepts_for_field(self, field_id: int) -> list[Concept]:
        """Return every concept in a field, with its facts, ordered by id."""
        with self._transaction() as session:
            return list(
                session.scalars(
                    select(Concept)
                    .where(Concept.field_id == field_id)
                    .options(*_CONCEPT_LOAD_OPTIONS)
                    .order_by(Concept.id)
                ).all()
            )

    def delete_concept(self, concept_id: int) -> None:
        """Delete a concept together with its facts and attempts."""
        with self._transaction() as session:
            # A concept's facts are not an ORM cascade, and the foreign key is
            # cascading in the schema rather than in the ORM's deletes.
            session.execute(delete(Fact).where(Fact.concept_id == concept_id))
            session.delete(session.get_one(Concept, concept_id))

    def get_concepts_for_selection(self) -> list[ConceptEvaluationData]:
        """Return data on all valid concepts for concept selection."""
        with self._transaction() as session:
            concepts = session.scalars(
                select(Concept)
                .where(Concept.valid)
                .options(selectinload(Concept.attempts))
                .order_by(Concept.id)
            ).all()
            return [concept.get_evaluation_data() for concept in concepts]

    def create_fact(
        self,
        concept_id: int,
        field_column_id: int,
        value_str: str | None,
        value_blob: bytes | None,
    ) -> Fact:
        """Create a fact at the concept and field column.

        Image columns take `value_blob`; all other data types take `value_str`.

        Raises:
            ValueError: If the value does not fit the column, the column is not in
                the concept's field, or the column's uniqueness would be broken.

        """
        with self._transaction() as session:
            concept = session.get_one(Concept, concept_id)
            field_column = session.get_one(FieldColumn, field_column_id)

            if field_column.field_id != concept.field_id:
                msg = "The field column is not in the concept's field."
                raise ValueError(msg)
            self._check_fact_value(field_column, value_str, value_blob)
            if field_column.enforce_uniqueness and self._value_taken(
                session, field_column_id, value_str, value_blob
            ):
                msg = f"Another concept already has this value in {field_column.name}."
                raise ValueError(msg)

            fact = Fact(
                concept_id=concept_id,
                field_column_id=field_column_id,
                value_str=value_str,
                value_blob=value_blob,
            )
            session.add(fact)
        return self.get_fact(concept_id, field_column_id)

    def get_fact(self, concept_id: int, field_column_id: int) -> Fact:
        """Get the fact tied to the concept and field column."""
        with self._transaction() as session:
            return session.get_one(
                Fact, (concept_id, field_column_id), options=_FACT_LOAD_OPTIONS
            )

    def update_fact(
        self,
        concept_id: int,
        field_column_id: int,
        value_str: str | None,
        value_blob: bytes | None,
    ) -> Fact:
        """Change the value of an existing fact and return it.

        Raises:
            ValueError: If the value does not fit the column or the column's
                uniqueness would be broken.

        """
        with self._transaction() as session:
            fact = session.get_one(Fact, (concept_id, field_column_id))
            field_column = session.get_one(FieldColumn, field_column_id)

            self._check_fact_value(field_column, value_str, value_blob)
            if field_column.enforce_uniqueness and self._value_taken(
                session,
                field_column_id,
                value_str,
                value_blob,
                concept_id=concept_id,
            ):
                msg = f"Another concept already has this value in {field_column.name}."
                raise ValueError(msg)

            fact.value_str = value_str
            fact.value_blob = value_blob
        return self.get_fact(concept_id, field_column_id)

    def delete_fact(self, concept_id: int, field_column_id: int) -> None:
        """Delete the fact tied to the concept and field column."""
        with self._transaction() as session:
            session.delete(session.get_one(Fact, (concept_id, field_column_id)))

    def add_attempt(
        self,
        concept_id: int,
        timestamp_ms: int,
        response_time_ms: int,
        was_correct: bool,
    ) -> Attempt:
        """Add an attempt to history."""
        with self._transaction() as session:
            attempt = Attempt(
                concept_id=concept_id,
                timestamp_ms=timestamp_ms,
                response_time_ms=response_time_ms,
                was_correct=was_correct,
            )
            session.add(attempt)
        return attempt

    def get_attempt_history(self) -> list[Attempt]:
        """Return every attempt on a valid concept, oldest first.

        The concept selector replays this to build the LSTM's input sequence.
        """
        with self._transaction() as session:
            return list(
                session.scalars(
                    select(Attempt)
                    .join(Concept)
                    .where(Concept.valid)
                    .order_by(Attempt.timestamp_ms, Attempt.id)
                ).all()
            )

    @staticmethod
    def _check_fact_value(
        field_column: FieldColumn, value_str: str | None, value_blob: bytes | None
    ) -> None:
        """Raise a `ValueError` if the value is stored in the wrong slot."""
        if field_column.data_type == DataType.Image:
            if value_str is not None:
                msg = "Image columns store their value in value_blob."
                raise ValueError(msg)
        elif value_blob is not None:
            msg = f"{field_column.data_type.name} columns store values in value_str."
            raise ValueError(msg)

    @staticmethod
    def _value_taken(
        session: Session,
        field_column_id: int,
        value_str: str | None,
        value_blob: bytes | None,
        concept_id: int | None = None,
    ) -> bool:
        """Return if another fact in the field column already has this value.

        A fact belonging to `concept_id` is not counted, so a fact can be
        updated to the value it already has.
        """
        if value_str is None and value_blob is None:
            return False
        value_matches = (
            Fact.value_str == value_str
            if value_str is not None
            else Fact.value_blob == value_blob
        )
        duplicate = select(Fact.concept_id).where(
            Fact.field_column_id == field_column_id, value_matches
        )
        if concept_id is not None:
            duplicate = duplicate.where(Fact.concept_id != concept_id)
        return session.scalar(select(duplicate.exists())) or False
