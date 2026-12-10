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
# - Aniketh Kancherla
#
# This file header was last modified 6 Dec 2026.
"""Choose the database concept with the highest predicted error probability."""

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from ece539_adaptive_study_g17.database.attempt import Attempt
from ece539_adaptive_study_g17.database.concept import Concept, ConceptEvaluationData
from ece539_adaptive_study_g17.database.database_controller import DatabaseController
from ece539_adaptive_study_g17.prediction.lstm_data import (
    FEATURE_NAMES,
    HistoryStep,
    LSTMPredictor,
)
from ece539_adaptive_study_g17.prediction.lstm_model import LSTMErrorModel


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _features(summary: ConceptEvaluationData) -> dict[str, float]:
    """Copy the six numeric fields; the existing LSTM adapter scales them later."""
    features = {}
    for name in FEATURE_NAMES:
        features[name] = getattr(summary, name)
    return features


@dataclass
class _PredictionRequest:
    """Keep a model embedding ID separate from the concept's database ID."""

    history: list[HistoryStep]
    concept_id: int
    features: dict[str, float]
    prediction_timestamp_ms: int


class ConceptSelector:
    """Load one model, then re-read saved attempts before each selection.

    User concepts have no EdNet identity, even if a database ID happens to equal
    an embedding index. They use ID zero. Only an explicit source-key mapping
    can identify a training concept, e.g. {42: "ednet:tag:10"} for imported data.
    No weights are trained or saved while the learner uses the app.
    """

    def __init__(
        self,
        concept_selector_file: Path,
        database_controller: DatabaseController,
        *,
        concept_keys: Mapping[int, str] | None = None,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        """Load a trusted seven-input mixed-history checkpoint on the CPU."""
        checkpoint = torch.load(
            concept_selector_file, map_location="cpu", weights_only=True
        )
        if checkpoint.get("input_fields") != ["concept_id", *FEATURE_NAMES]:
            message = "Choose a checkpoint with the seven README inputs."
            raise ValueError(message)
        if checkpoint.get("feature_names") != list(FEATURE_NAMES):
            message = "Checkpoint feature order does not match the training adapter."
            raise ValueError(message)
        if checkpoint.get("history_mode", "mixed") != "mixed":
            message = "The app currently supports mixed-history checkpoints only."
            raise ValueError(message)
        max_length = checkpoint["max_length"]
        if not isinstance(max_length, int) or max_length < 1:
            message = "Checkpoint sequence length must be positive."
            raise ValueError(message)
        model = LSTMErrorModel(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        self._vocabulary = checkpoint["concept_vocab"]
        embedding_count = checkpoint["model_config"]["concept_count"]
        for embedding_id in self._vocabulary.values():
            if (
                not isinstance(embedding_id, int)
                or embedding_id <= 0
                or embedding_id >= embedding_count
            ):
                message = "Checkpoint vocabulary contains an invalid embedding ID."
                raise ValueError(message)
        self._predictor = LSTMPredictor(model, max_length=max_length)
        self._history_length = max_length - 1
        self._database = database_controller
        self._concept_keys = dict(concept_keys or {})
        self._clock_ms = clock_ms

    def _embedding_id(self, database_id: int) -> int:
        """Unknown app concepts share zero without sharing their history summaries."""
        source_key = self._concept_keys.get(database_id)
        return self._vocabulary.get(source_key, 0)

    def _history(self, now_ms: int) -> tuple[list[HistoryStep], dict[int, Concept]]:
        """Reconstruct each past question's summaries before its answer was known.

        The database stores answer time and response duration, so their difference
        estimates presentation time. Replay completed attempts strictly before
        that presentation, just like prepare_targets. Never compute a past row
        from today's final accuracy or include its own correctness in its inputs.
        """
        attempts = []
        for attempt in self._database.get_attempt_history():
            if attempt.timestamp_ms < now_ms:
                attempts.append(attempt)
        concept_histories = {}
        history_by_id = {}
        available_index = 0

        recent_attempts = []
        if self._history_length > 0:
            start_index = max(0, len(attempts) - self._history_length)
            recent_attempts = attempts[start_index:]
        presentations = sorted(
            recent_attempts,
            key=lambda attempt: attempt.timestamp_ms - attempt.response_time_ms,
        )
        for target in presentations:
            presentation_ms = max(0, target.timestamp_ms - target.response_time_ms)
            while (
                available_index < len(attempts)
                and attempts[available_index].timestamp_ms < presentation_ms
            ):
                self._add_attempt(concept_histories, attempts[available_index])
                available_index += 1
            if target.concept_id not in concept_histories:
                concept_histories[target.concept_id] = Concept(id=target.concept_id)
            state = concept_histories[target.concept_id]
            history_by_id[target.id] = HistoryStep(
                features=_features(state.get_evaluation_data()),
                concept_ids=(self._embedding_id(target.concept_id),),
                timestamp_ms=target.timestamp_ms,
            )

        for attempt in attempts[available_index:]:
            self._add_attempt(concept_histories, attempt)
        history = []
        for attempt in recent_attempts:
            history.append(history_by_id[attempt.id])
        return history, concept_histories

    @staticmethod
    def _add_attempt(concept_histories: dict[int, Concept], attempt: Attempt) -> None:
        """Update a transient replay state; never mutate database-owned objects."""
        if attempt.concept_id not in concept_histories:
            concept_histories[attempt.concept_id] = Concept(id=attempt.concept_id)
        state = concept_histories[attempt.concept_id]
        state.attempts.append(
            Attempt(
                timestamp_ms=attempt.timestamp_ms,
                response_time_ms=attempt.response_time_ms,
                was_correct=attempt.was_correct,
            )
        )

    def select_concept(self, concept_eval_data: list[ConceptEvaluationData]) -> int:
        """Return the database ID of the highest-error candidate.

        Scores are probabilities of an incorrect answer, so larger is preferred.
        Exact ties favor fewer attempts, then the smaller database ID. Empty and
        non-finite results fail clearly instead of silently choosing randomly.
        """
        if not concept_eval_data:
            message = "No candidate concepts are available."
            raise ValueError(message)
        now_ms = self._clock_ms()
        history, concept_histories = self._history(now_ms)
        best_concept_id = None
        best_probability = -1.0
        fewest_attempts = 0
        for candidate in concept_eval_data:
            if candidate.concept_id not in concept_histories:
                concept_histories[candidate.concept_id] = Concept(
                    id=candidate.concept_id
                )
            state = concept_histories[candidate.concept_id]
            summary = state.get_evaluation_data()
            request = _PredictionRequest(
                history,
                self._embedding_id(candidate.concept_id),
                _features(summary),
                now_ms,
            )
            probability = self._predictor.predict_error(request)
            if not math.isfinite(probability):
                message = "The concept model returned an invalid probability."
                raise ValueError(message)
            choose_candidate = best_concept_id is None or probability > best_probability
            if probability == best_probability:
                fewer_attempts = summary.attempt_count < fewest_attempts
                same_attempts = summary.attempt_count == fewest_attempts
                smaller_id = candidate.concept_id < best_concept_id
                if fewer_attempts or (same_attempts and smaller_id):
                    choose_candidate = True
            if choose_candidate:
                best_concept_id = candidate.concept_id
                best_probability = probability
                fewest_attempts = summary.attempt_count
        return best_concept_id
