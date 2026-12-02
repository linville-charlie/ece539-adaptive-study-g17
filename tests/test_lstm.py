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
# - Charlie Linville
#
# This file header was last modified 2 Dec 2026.
"""Check the six-feature training and prediction input."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict, Unpack

import torch

from ece539_adaptive_study_g17.prediction.lstm_data import (
    FEATURE_NAMES,
    HistoryStep,
    LSTMPredictor,
    SourceEvent,
    TargetRow,
    collate_samples,
    feature_row,
    load_samples,
    make_samples,
)
from ece539_adaptive_study_g17.prediction.lstm_model import LSTMErrorModel
from ece539_adaptive_study_g17.prediction.train_lstm import train_lstm

EMPTY: dict[str, float] = {
    "attempt_count": 0,
    "avg_response_time_ms": 0,
    "accuracy": 0.0,
    "recent_avg_response_time_ms": 0,
    "recent_accuracy": 0.0,
    "correct_streak": 0,
}
AFTER_CORRECT: dict[str, float] = {
    "attempt_count": 1,
    "avg_response_time_ms": 1000,
    "accuracy": 1.0,
    "recent_avg_response_time_ms": 1000,
    "recent_accuracy": 1.0,
    "correct_streak": 1,
}


class TargetChanges(TypedDict, total=False):
    prediction_timestamp_ms: int
    history_end_index: int
    label_error: int
    weight: float


def target(
    interaction_id: str,
    concept_id: int,
    features: dict[str, float],
    **changes: Unpack[TargetChanges],
) -> TargetRow:
    return {
        "learner_id": "learner",
        "interaction_id": interaction_id,
        "embedding_concept_id": concept_id,
        "prediction_timestamp_ms": changes.get("prediction_timestamp_ms", 0),
        "history_end_index": changes.get("history_end_index", 0),
        "features": features,
        "label_error": changes.get("label_error", 0),
        "weight": changes.get("weight", 1.0),
    }


def example() -> tuple[list[SourceEvent], list[TargetRow]]:
    events: list[SourceEvent] = [
        {"learner_id": "learner", "interaction_id": "a1", "timestamp_ms": 1000},
        {"learner_id": "learner", "interaction_id": "a2", "timestamp_ms": 2500},
        {"learner_id": "learner", "interaction_id": "a3", "timestamp_ms": 4000},
    ]
    targets: list[TargetRow] = [
        target("a1", 1, EMPTY, weight=0.5),
        target("a1", 2, EMPTY, weight=0.5),
        target(
            "a2",
            1,
            AFTER_CORRECT,
            prediction_timestamp_ms=2000,
            history_end_index=1,
            label_error=1,
        ),
        target(
            "a3",
            2,
            AFTER_CORRECT,
            prediction_timestamp_ms=2500,
            history_end_index=2,
        ),
    ]
    return events, targets


def test_six_features_and_cold_start() -> None:
    assert feature_row(EMPTY).tolist() == [0.0] * 6
    row = feature_row(AFTER_CORRECT)
    assert row.shape == (6,)
    assert row[2] == 1.0
    assert row[4] == 1.0
    assert row[0] > 0
    assert row[1] > 0


def test_history_excludes_target_and_simultaneous_answer() -> None:
    events, targets = example()
    samples = make_samples(events, targets)

    assert sum(sample.weight for sample in samples[:2]) == 1
    assert samples[2].features.shape == (2, 6)
    assert samples[2].history_concept_ids.tolist() == [[1, 2], [0, 0]]
    assert samples[2].error == 1
    assert samples[3].features.shape == (2, 6)

    changed = [*targets]
    changed[2] = targets[2].copy()
    changed[2]["label_error"] = 0
    assert torch.equal(samples[2].features, make_samples(events, changed)[2].features)


def test_loads_ednet_jsonl_by_learner(tmp_path: Path) -> None:
    events, targets = example()
    source_path = tmp_path / "source.jsonl"
    target_path = tmp_path / "targets.jsonl"
    source_path.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    target_path.write_text(
        "".join(json.dumps(row) + "\n" for row in targets), encoding="utf-8"
    )

    samples = list(load_samples(source_path, target_path))
    assert len(samples) == len(targets)
    assert samples[2].history_concept_ids.tolist() == [[1, 2], [0, 0]]


def test_training_and_prediction_use_six_values() -> None:
    events, targets = example()
    samples = make_samples(events, targets)
    model = LSTMErrorModel(concept_count=3)
    batch = collate_samples(samples)

    assert batch[0].shape[0] == len(samples)
    assert batch[0].shape[2] == len(FEATURE_NAMES)
    epochs = 2
    losses = train_lstm(model, [batch], epochs=epochs)
    assert len(losses) == epochs
    assert all(loss >= 0 for loss in losses)

    request = SimpleNamespace(
        history=[HistoryStep(EMPTY, (1, 2), 1000)],
        concept_id=1,
        features=AFTER_CORRECT,
        prediction_timestamp_ms=2000,
    )
    assert 0 <= LSTMPredictor(model).predict_error(request) <= 1
