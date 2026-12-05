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
# - Aniketh Kancherla
#
# This file header was last modified 5 Dec 2026.
"""Prepare concept histories for the LSTM."""

import json
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from math import log1p
from pathlib import Path
from typing import NotRequired, Protocol, TypedDict, cast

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
    concept_id: NotRequired[str]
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


def _iter_samples(
    events: Sequence[SourceEvent],
    targets: Sequence[TargetRow],
    max_length: int = 50,
    history_mode: str = "mixed",
) -> Iterator[LSTMSample]:
    """Cache numeric rows once per learner, then select safe history slices.

    mixed preserves Charlie's averaged past-question summaries. target keeps each
    concept's own past summaries without averaging unrelated tags. Neither mode
    includes an answer available at or after the target presentation time.
    """
    if max_length < 1 or history_mode not in {"mixed", "target"}:
        message = "use positive max_length and mixed or target history"
        raise ValueError(message)
    times = []
    rows_by_event = defaultdict(list)
    for target in targets:
        rows_by_event[target["interaction_id"]].append(target)
    histories = defaultdict(list)
    for index, event in enumerate(events):
        timestamp = event["timestamp_ms"]
        if times and timestamp < times[-1]:
            message = "source events must be sorted by answer availability"
            raise ValueError(message)
        times.append(timestamp)
        rows = rows_by_event[event["interaction_id"]]
        if history_mode == "mixed":
            features = {}
            for name in FEATURE_NAMES:
                features[name] = sum(row["features"][name] for row in rows) / len(rows)
            ids = tuple(row["embedding_concept_id"] for row in rows)
            histories["mixed"].append((index, timestamp, feature_row(features), ids))
        else:
            for row in rows:
                # Source tags distinguish unseen concepts even when both embed as zero.
                tag = row.get("concept_id", str(row["embedding_concept_id"]))
                histories[tag].append(
                    (
                        index,
                        timestamp,
                        feature_row(row["features"]),
                        (row["embedding_concept_id"],),
                    )
                )
    cached = {}
    for tag, steps in histories.items():
        cached[tag] = (
            [step[0] for step in steps],
            [step[1] for step in steps],
            torch.stack([step[2] for step in steps]),
            [step[3] for step in steps],
        )
    for target in targets:
        tag = "mixed"
        if history_mode == "target":
            tag = target.get("concept_id", str(target["embedding_concept_id"]))
        indices, timestamps, values, concept_ids = cached[tag]
        end = min(
            bisect_left(indices, target["history_end_index"]),
            bisect_left(timestamps, target["prediction_timestamp_ms"]),
        )
        start = max(0, end - max_length + 1)
        features = torch.cat(
            (values[start:end], feature_row(target["features"]).unsqueeze(0))
        )
        past_ids = concept_ids[start:end]
        tag_count = max((len(ids) for ids in past_ids), default=1)
        ids = torch.zeros((len(features), tag_count), dtype=torch.long)
        for index, tags in enumerate(past_ids):
            ids[index, : len(tags)] = torch.tensor(tags)
        yield LSTMSample(
            features,
            ids,
            target["embedding_concept_id"],
            float(target["label_error"]),
            target["weight"],
        )


def make_samples(
    events: Sequence[SourceEvent],
    targets: Sequence[TargetRow],
    max_length: int = 50,
    history_mode: str = "mixed",
) -> list[LSTMSample]:
    """Keep the existing list interface for callers that need all learner samples."""
    return list(_iter_samples(events, targets, max_length, history_mode))


def _read_jsonl(path: Path) -> Iterator[dict]:
    """Read records in the order written by the EdNet preparation step."""
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def load_samples(
    source_path: Path,
    target_path: Path,
    max_length: int = 50,
    history_mode: str = "mixed",
) -> Iterator[LSTMSample]:
    """Load prepared source and target JSONL one learner at a time."""
    source_groups = groupby(_read_jsonl(source_path), key=lambda row: row["learner_id"])
    target_groups = groupby(_read_jsonl(target_path), key=lambda row: row["learner_id"])
    for (source_id, events), (target_id, targets) in zip(
        source_groups, target_groups, strict=True
    ):
        if source_id != target_id:
            raise ValueError("learner_id")
        yield from _iter_samples(
            cast(list[SourceEvent], list(events)),
            cast(list[TargetRow], list(targets)),
            max_length,
            history_mode,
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
