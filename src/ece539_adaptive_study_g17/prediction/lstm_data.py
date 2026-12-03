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
# This file header was last modified 28 Nov 2026.
"""Prepare concept histories for the LSTM."""

import json
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from math import log1p
from pathlib import Path
from typing import Protocol, TypedDict, cast

import torch
from torch.nn.utils.rnn import pad_sequence

from ece539_adaptive_study_g17.prediction.lstm_model import LSTMErrorModel

FEATURE_NAMES = (
    "attempt_count",
    "avg_response_time_ms",
    "accuracy",
    "recent_avg_response_time_ms",
    "recent_accuracy",
    "correct_streak",
)
TIME_FEATURES = {"avg_response_time_ms", "recent_avg_response_time_ms"}
COUNT_FEATURES = {"attempt_count", "correct_streak"}


class SourceEvent(TypedDict):
    """Fields used from one question in the source JSONL."""

    learner_id: str
    interaction_id: str
    timestamp_ms: int


class TargetRow(TypedDict):
    """Fields used from one row in the target JSONL."""

    learner_id: str
    interaction_id: str
    embedding_concept_id: int
    prediction_timestamp_ms: int
    history_end_index: int
    features: dict[str, float]
    label_error: int
    weight: float


@dataclass(frozen=True)
class HistoryStep:
    """One earlier answered question and its features at presentation."""

    features: Mapping[str, float]
    concept_ids: tuple[int, ...]
    timestamp_ms: int


class PredictionRequest(Protocol):
    """A candidate concept and the learner's earlier questions."""

    history: Sequence[HistoryStep]
    concept_id: int
    features: Mapping[str, float]
    prediction_timestamp_ms: int


def feature_row(features: Mapping[str, float]) -> torch.Tensor:
    """Scale the six values in the order expected by the model."""
    values = []
    for name in FEATURE_NAMES:
        value = features[name]
        if name in TIME_FEATURES:
            values.append(log1p(value / 1000))
        elif name in COUNT_FEATURES:
            values.append(log1p(value))
        else:
            values.append(value)
    return torch.tensor(values, dtype=torch.float32)


def feature_sequence(
    history: Sequence[HistoryStep],
    features: Mapping[str, float],
    timestamp_ms: int,
    max_length: int = 50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add the target after questions answered before its presentation."""
    if max_length < 1:
        raise ValueError("max_length")
    prior = sorted(
        (step for step in history if step.timestamp_ms < timestamp_ms),
        key=lambda step: step.timestamp_ms,
    )
    prior = prior[-(max_length - 1) :] if max_length > 1 else []
    rows = [feature_row(step.features) for step in prior]
    rows.append(feature_row(features))

    tag_count = max((len(step.concept_ids) for step in prior), default=1)
    ids = torch.zeros((len(rows), tag_count), dtype=torch.long)
    for index, step in enumerate(prior):
        ids[index, : len(step.concept_ids)] = torch.tensor(step.concept_ids)
    return torch.stack(rows), ids


@dataclass
class LSTMSample:
    """A target answer paired with its earlier history."""

    features: torch.Tensor
    history_concept_ids: torch.Tensor
    concept_id: int
    error: float
    weight: float


def make_samples(
    events: Sequence[SourceEvent],
    targets: Sequence[TargetRow],
    max_length: int = 50,
) -> list[LSTMSample]:
    """Use one learner's source events and six-feature training targets."""
    targets_by_event = defaultdict(list)
    for target in targets:
        targets_by_event[target["interaction_id"]].append(target)

    history = []
    for event in events:
        rows = targets_by_event[event["interaction_id"]]
        features = {
            name: sum(row["features"][name] for row in rows) / len(rows)
            for name in FEATURE_NAMES
        }
        history.append(
            HistoryStep(
                features=features,
                concept_ids=tuple(row["embedding_concept_id"] for row in rows),
                timestamp_ms=event["timestamp_ms"],
            )
        )

    samples = []
    for target in targets:
        end = target["history_end_index"]
        features, ids = feature_sequence(
            history[:end],
            target["features"],
            target["prediction_timestamp_ms"],
            max_length,
        )
        samples.append(
            LSTMSample(
                features=features,
                history_concept_ids=ids,
                concept_id=target["embedding_concept_id"],
                error=float(target["label_error"]),
                weight=target["weight"],
            )
        )
    return samples


def _read_jsonl(path: Path) -> Iterator[dict]:
    """Read records in the order written by the EdNet preparation step."""
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def load_samples(
    source_path: Path, target_path: Path, max_length: int = 50
) -> Iterator[LSTMSample]:
    """Load prepared source and target JSONL one learner at a time."""
    source_groups = groupby(_read_jsonl(source_path), key=lambda row: row["learner_id"])
    target_groups = groupby(_read_jsonl(target_path), key=lambda row: row["learner_id"])
    for (source_id, events), (target_id, targets) in zip(
        source_groups, target_groups, strict=True
    ):
        if source_id != target_id:
            raise ValueError("learner_id")
        yield from make_samples(
            cast(list[SourceEvent], list(events)),
            cast(list[TargetRow], list(targets)),
            max_length,
        )


def collate_samples(samples: list[LSTMSample]) -> tuple[torch.Tensor, ...]:
    """Pad samples into one training batch."""
    max_length = max(len(sample.features) for sample in samples)
    max_tags = max(sample.history_concept_ids.shape[1] for sample in samples)
    history_ids = torch.zeros((len(samples), max_length, max_tags), dtype=torch.long)
    for index, sample in enumerate(samples):
        ids = sample.history_concept_ids
        history_ids[index, : len(ids), : ids.shape[1]] = ids
    return (
        pad_sequence([sample.features for sample in samples], batch_first=True),
        history_ids,
        torch.tensor([len(sample.features) for sample in samples]),
        torch.tensor([sample.concept_id for sample in samples]),
        torch.tensor([sample.error for sample in samples]),
        torch.tensor([sample.weight for sample in samples]),
    )


class LSTMPredictor:
    """Predict the chance of a wrong answer for one candidate concept."""

    def __init__(self, model: LSTMErrorModel, max_length: int = 50) -> None:
        """Set up the trained model and history length."""
        self.model = model
        self.max_length = max_length

    def predict_error(self, request: PredictionRequest) -> float:
        """Return the error probability for the requested concept."""
        features, history_ids = feature_sequence(
            request.history,
            request.features,
            request.prediction_timestamp_ms,
            self.max_length,
        )
        device = next(self.model.parameters()).device
        probability = self.model.predict_error_batch(
            features.unsqueeze(0).to(device),
            history_ids.unsqueeze(0).to(device),
            torch.tensor([len(features)]),
            torch.tensor([request.concept_id], device=device),
        )
        return probability.item()
