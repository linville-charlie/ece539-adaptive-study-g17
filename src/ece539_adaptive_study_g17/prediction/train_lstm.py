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
# This file header was last modified 9 Dec 2026.
"""Train the error predictor on learner answer sequences."""

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from ece539_adaptive_study_g17.training.prepare_targets import validate_split_learners
from ece539_adaptive_study_g17.training.records import FEATURE_NAMES as README_FIELDS
from ece539_adaptive_study_g17.training.records import read_json

from .lstm_data import FEATURE_NAMES, LSTMSample, collate_samples, load_samples
from .lstm_model import LSTMErrorModel


def train_lstm(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, ...]],
    epochs: int = 10,
    learning_rate: float = 0.001,
) -> list[float]:
    """Return the average weighted loss after each epoch using reusable batches."""
    if epochs > 1 and iter(batches) is batches:
        raise ValueError("batches")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    device = next(model.parameters()).device
    losses = []

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total_weight = 0.0
        progress_interval = 500
        for batch_number, batch in enumerate(batches, start=1):
            features, history_ids, lengths, concepts, labels, weights = batch
            features = features.to(device)
            history_ids = history_ids.to(device)
            concepts = concepts.to(device)
            labels = labels.to(device).float()
            weights = weights.to(device)
            optimizer.zero_grad()
            logits = model(features, history_ids, lengths, concepts)
            row_loss = nn.functional.binary_cross_entropy_with_logits(
                logits, labels, reduction="none"
            )
            loss = (row_loss * weights).sum() / weights.sum()
            loss.backward()
            optimizer.step()
            total_loss += (row_loss * weights).sum().item()
            total_weight += weights.sum().item()
            if batch_number % progress_interval == 0:
                print(
                    f"Epoch {len(losses) + 1}, batch {batch_number}: "
                    f"loss {total_loss / total_weight:.4f}",
                    flush=True,
                )
        if total_weight == 0:
            raise ValueError("batches")
        losses.append(total_loss / total_weight)
        print(f"Epoch {len(losses)}: training loss {losses[-1]:.4f}", flush=True)

    return losses


class StudyDataset(IterableDataset):
    """Connect the extractor's files to Charlie's merged load_samples() function.

    A new iterator is opened each epoch. Loading and sequence construction remain
    in lstm_data.py; this wrapper only checks metadata and selects the files.
    """

    def __init__(
        self,
        dataset_dir: Path,
        split: str,
        max_length: int = 50,
        source_dir: Path | None = None,
        max_samples: int | None = None,
    ) -> None:
        """Use the saved training vocabulary and the existing learner splits."""
        if split not in {"train", "validation", "test"} or max_length < 1:
            message = "use a valid split and positive max_length"
            raise ValueError(message)
        if max_samples is not None and max_samples < 1:
            message = "max_samples must be positive"
            raise ValueError(message)
        manifest = read_json(dataset_dir.joinpath("manifest.json"))
        if tuple(manifest["feature_names"]) != README_FIELDS:
            message = "use a target dataset with the seven README fields"
            raise ValueError(message)
        if tuple(FEATURE_NAMES) != README_FIELDS[1:]:
            message = "extractor and LSTM feature orders do not match"
            raise ValueError(message)
        if source_dir is None:
            source_dir = Path(manifest["source_dataset"])
        validate_split_learners(read_json(source_dir.joinpath("manifest.json")))
        self.source_path = source_dir.joinpath(f"{split}.jsonl")
        self.target_path = dataset_dir.joinpath(f"{split}.jsonl")
        self.concept_vocab = read_json(dataset_dir.joinpath("vocabularies.json"))[
            "concepts"
        ]
        self.max_length = max_length
        self.max_samples = max_samples

    def __iter__(self) -> Iterator[LSTMSample]:
        """Read one learner at a time using the teammate's source/target adapter."""
        samples = load_samples(self.source_path, self.target_path, self.max_length)
        for index, sample in enumerate(samples, start=1):
            yield sample
            if self.max_samples is not None and index >= self.max_samples:
                return


@torch.no_grad()
def evaluate(model: nn.Module, batches: Iterable[tuple[torch.Tensor, ...]]) -> dict:
    """Measure weighted loss and accuracy without updating model weights."""
    model.eval()
    device = next(model.parameters()).device
    total_loss = 0.0
    total_correct = 0.0
    total_weight = 0.0
    for batch in batches:
        features, history_ids, lengths, concepts, labels, weights = batch
        features = features.to(device)
        history_ids = history_ids.to(device)
        concepts = concepts.to(device)
        labels = labels.to(device)
        weights = weights.to(device)
        logits = model(features, history_ids, lengths, concepts)
        losses = nn.functional.binary_cross_entropy_with_logits(
            logits, labels, reduction="none"
        )
        total_loss += (losses * weights).sum().item()
        total_correct += (((logits >= 0) == labels.bool()) * weights).sum().item()
        total_weight += weights.sum().item()
    if total_weight == 0:
        message = "evaluation split has no samples"
        raise ValueError(message)
    return {"loss": total_loss / total_weight, "accuracy": total_correct / total_weight}


def main() -> None:
    """Train on the prepared seven-field dataset, validate, and save a checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=539)
    parser.add_argument(
        "--device", default="cpu", help="cpu, cuda, or mps if available"
    )
    parser.add_argument(
        "--max-samples", type=int, help="Limit each split for a quick smoke run"
    )
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(arguments.output)
    if arguments.epochs < 1 or arguments.batch_size < 1 or arguments.learning_rate <= 0:
        parser.error("epochs, batch-size, and learning-rate must be positive")
    torch.manual_seed(arguments.seed)
    datasets = {}
    loaders = {}
    for split in ("train", "validation"):
        datasets[split] = StudyDataset(
            arguments.dataset_dir,
            split,
            arguments.max_length,
            arguments.source_dir,
            arguments.max_samples,
        )
        loaders[split] = DataLoader(
            datasets[split],
            batch_size=arguments.batch_size,
            collate_fn=collate_samples,
            num_workers=0,
        )
    concept_vocab = datasets["train"].concept_vocab
    model_config = {
        "concept_count": max(concept_vocab.values(), default=0) + 1,
        "hidden_size": 32,
        "embedding_size": 8,
    }
    model = LSTMErrorModel(**model_config).to(arguments.device)
    losses = train_lstm(
        model, loaders["train"], arguments.epochs, arguments.learning_rate
    )
    validation = evaluate(model, loaders["validation"])
    checkpoint = {
        "format_version": 2,
        "sequence_policy": (
            "Charlie lstm-six: prior question summaries and tag embeddings"
        ),
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "input_fields": list(README_FIELDS),
        "feature_names": list(FEATURE_NAMES),
        "encoding": "six summaries (log times/counts) plus embedded concept ID",
        "concept_vocab": concept_vocab,
        "max_length": arguments.max_length,
        "seed": arguments.seed,
        "training_losses": losses,
        "validation": validation,
        "max_samples": arguments.max_samples,
        "dataset_dir": str(arguments.dataset_dir.resolve()),
        "learning_rate": arguments.learning_rate,
        "batch_size": arguments.batch_size,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, arguments.output)
    print(f"Validation: {json.dumps(validation)}")
    print(f"Saved checkpoint to {arguments.output}")


if __name__ == "__main__":
    main()
