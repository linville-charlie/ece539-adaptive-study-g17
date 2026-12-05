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
"""Train the error predictor on learner answer sequences."""

import argparse
import json
import math
from collections.abc import Iterable, Iterator
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from ece539_adaptive_study_g17.training.prepare_targets import validate_split_learners
from ece539_adaptive_study_g17.training.records import FEATURE_NAMES as README_FIELDS
from ece539_adaptive_study_g17.training.records import read_json

from .lstm_data import FEATURE_NAMES, LSTMSample, collate_samples, load_samples
from .lstm_model import LSTMErrorModel

ERROR_THRESHOLD = 0.5


def train_epoch(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, ...]],
    optimizer: torch.optim.Optimizer,
    concept_dropout: float = 0.0,
) -> float:
    """Train once using the same optimizer state across epochs."""
    model.train()
    device = next(model.parameters()).device
    total_loss = total_weight = 0.0
    progress_interval = 500
    for batch_number, batch in enumerate(batches, start=1):
        features, history_ids, lengths, concepts, labels, weights = batch
        features, history_ids = features.to(device), history_ids.to(device)
        concepts, labels, weights = (
            concepts.to(device),
            labels.to(device),
            weights.to(device),
        )
        if concept_dropout:
            # Pretend a known concept is new, keeping all six summaries intact.
            # Hide its ID in both the target and matching earlier history tags.
            hide_concept = torch.rand(concepts.shape, device=device) < concept_dropout
            matching_history = history_ids == concepts[:, None, None]
            history_ids = history_ids.masked_fill(
                hide_concept[:, None, None] & matching_history, 0
            )
            concepts = concepts.masked_fill(hide_concept, 0)
        optimizer.zero_grad()
        logits = model(features, history_ids, lengths, concepts)
        losses = nn.functional.binary_cross_entropy_with_logits(
            logits, labels.float(), reduction="none"
        )
        loss = (losses * weights).sum() / weights.sum()
        loss.backward()
        optimizer.step()
        total_loss += (losses * weights).sum().item()
        total_weight += weights.sum().item()
        if batch_number % progress_interval == 0:
            print(
                f"Batch {batch_number}: training loss {total_loss / total_weight:.4f}",
                flush=True,
            )
    if total_weight == 0:
        message = "training split has no samples"
        raise ValueError(message)
    return total_loss / total_weight


def train_lstm(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, ...]],
    epochs: int = 10,
    learning_rate: float = 0.001,
) -> list[float]:
    """Keep the existing training API; the CLI adds validation and early stopping."""
    if epochs > 1 and iter(batches) is batches:
        raise ValueError("batches")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    for epoch in range(epochs):
        losses.append(train_epoch(model, batches, optimizer))
        print(f"Epoch {epoch + 1}: training loss {losses[-1]:.4f}", flush=True)
    return losses


class StudyDataset(IterableDataset):
    """Connect the extractor's files to Charlie's merged load_samples() function.

    A new iterator is opened each epoch. Loading and sequence construction remain
    in lstm_data.py; this wrapper only checks metadata and selects the files.
    """

    def __init__(  # noqa: PLR0913 -- One optional history experiment setting.
        self,
        dataset_dir: Path,
        split: str,
        max_length: int = 50,
        source_dir: Path | None = None,
        max_samples: int | None = None,
        *,
        history_mode: str = "mixed",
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
        source_dir = source_dir or Path(manifest["source_dataset"])
        validate_split_learners(read_json(source_dir.joinpath("manifest.json")))
        self.source_path = source_dir.joinpath(f"{split}.jsonl")
        self.target_path = dataset_dir.joinpath(f"{split}.jsonl")
        self.concept_vocab = read_json(dataset_dir.joinpath("vocabularies.json"))[
            "concepts"
        ]
        self.max_length = max_length
        self.history_mode = history_mode
        self.max_samples = max_samples

    def __iter__(self) -> Iterator[LSTMSample]:
        """Read one learner at a time using the teammate's source/target adapter."""
        samples = load_samples(
            self.source_path, self.target_path, self.max_length, self.history_mode
        )
        for index, sample in enumerate(samples, start=1):
            yield sample
            if self.max_samples is not None and index >= self.max_samples:
                return


def weighted_auc(
    labels: np.ndarray, probabilities: np.ndarray, weights: np.ndarray
) -> float | None:
    """Compute weighted ranking accuracy, counting tied scores as half."""
    order = np.argsort(probabilities, kind="stable")
    probabilities, labels, weights = probabilities[order], labels[order], weights[order]
    _scores, starts = np.unique(probabilities, return_index=True)
    positive = np.add.reduceat(weights * labels, starts)
    negative = np.add.reduceat(weights * (1 - labels), starts)
    if positive.sum() == 0 or negative.sum() == 0:
        return None
    earlier_negative = np.cumsum(negative) - negative
    return float(
        np.sum(positive * (earlier_negative + negative / 2))
        / (positive.sum() * negative.sum())
    )


@torch.no_grad()
def evaluate(model: nn.Module, batches: Iterable[tuple[torch.Tensor, ...]]) -> dict:
    """Report weighted probability/ranking metrics, with no gradient updates."""
    model.eval()
    device = next(model.parameters()).device
    total_loss = total_correct = total_weight = 0.0
    labels_list, probabilities_list, weights_list = [], [], []
    for features, history_ids, lengths, concepts, labels, weights in batches:
        logits = model(
            features.to(device), history_ids.to(device), lengths, concepts.to(device)
        )
        logits = logits.cpu()
        losses = nn.functional.binary_cross_entropy_with_logits(
            logits, labels, reduction="none"
        )
        total_loss += (losses * weights).sum().item()
        total_correct += (((logits >= 0) == labels.bool()) * weights).sum().item()
        total_weight += weights.sum().item()
        labels_list.append(labels.numpy())
        weights_list.append(weights.numpy())
        probabilities_list.append(torch.sigmoid(logits).numpy())
    if total_weight == 0:
        message = "evaluation split has no samples"
        raise ValueError(message)
    labels = np.concatenate(labels_list).astype(np.float64)
    probabilities = np.concatenate(probabilities_list).astype(np.float64)
    weights = np.concatenate(weights_list).astype(np.float64)
    predicted_errors = probabilities >= ERROR_THRESHOLD
    error_weight = weights[labels == 1].sum()
    predicted_error_weight = weights[predicted_errors].sum()
    caught_error_weight = weights[predicted_errors & (labels == 1)].sum()
    return {
        "error_recall": (
            float(caught_error_weight / error_weight) if error_weight else None
        ),
        "error_precision": (
            float(caught_error_weight / predicted_error_weight)
            if predicted_error_weight
            else None
        ),
        "loss": total_loss / total_weight,
        "accuracy": total_correct / total_weight,
        "auroc": weighted_auc(labels, probabilities, weights),
        "brier_score": float(
            np.average((probabilities - labels) ** 2, weights=weights)
        ),
        "always_correct_accuracy": float(np.average(1 - labels, weights=weights)),
        "target_count": len(labels),
    }


def restore_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    expected: dict,
) -> dict:
    """Restore the selected epoch's model, Adam moments, and random state."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if "optimizer_state_dict" not in saved:
        message = "checkpoint has no optimizer state; start a fresh run"
        raise ValueError(message)
    for name, value in expected.items():
        # Earlier local checkpoints predate ID masking and used zero dropout.
        actual = saved.get(name, 0.0) if name == "concept_dropout" else saved.get(name)
        if actual != value:
            message = f"resume requires matching {name}"
            raise ValueError(message)
    model.load_state_dict(saved["model_state_dict"])
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    torch.set_rng_state(saved["torch_rng_state"])
    return saved


def main() -> None:  # noqa: PLR0912, PLR0915 -- Keep the training flow in one place.
    """Train on the prepared seven-field dataset, validate, and save a checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--history-mode", choices=("mixed", "target"), default="mixed")
    parser.add_argument(
        "--selection-metric", choices=("auroc", "loss"), default="auroc"
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--embedding-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=539)
    parser.add_argument(
        "--concept-dropout",
        type=float,
        default=0.0,
        help="Training-only probability of hiding the target concept's ID (0 to 1)",
    )
    parser.add_argument(
        "--device", default="cpu", help="cpu, cuda, or mps if available"
    )
    parser.add_argument(
        "--max-samples", type=int, help="Limit each split for a quick smoke run"
    )
    arguments = parser.parse_args()
    if arguments.output.exists() and arguments.resume != arguments.output:
        raise FileExistsError(arguments.output)
    if not 0 <= arguments.concept_dropout <= 1:
        parser.error("concept-dropout must be between zero and one")
    if arguments.epochs < 1 or arguments.batch_size < 1 or arguments.learning_rate <= 0:
        parser.error("epochs, batch-size, and learning-rate must be positive")
    if (
        min(
            arguments.patience,
            arguments.hidden_size,
            arguments.embedding_size,
            arguments.threads,
        )
        < 1
    ):
        parser.error("patience, model dimensions, and threads must be positive")
    torch.set_num_threads(arguments.threads)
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
            history_mode=arguments.history_mode,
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
        "hidden_size": arguments.hidden_size,
        "embedding_size": arguments.embedding_size,
    }
    model = LSTMErrorModel(**model_config).to(arguments.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=arguments.learning_rate)
    history = []
    start_epoch = 0
    best_score = -float("inf")
    stale_epochs = 0
    saved = None
    if arguments.resume:
        expected = {
            "model_config": model_config,
            "concept_vocab": concept_vocab,
            "history_mode": arguments.history_mode,
            "max_length": arguments.max_length,
            "selection_metric": arguments.selection_metric,
            "max_samples": arguments.max_samples,
            "batch_size": arguments.batch_size,
            "learning_rate": arguments.learning_rate,
            "concept_dropout": arguments.concept_dropout,
            "seed": arguments.seed,
            "dataset_dir": str(arguments.dataset_dir.resolve()),
        }
        saved = restore_checkpoint(arguments.resume, model, optimizer, expected)
        history, start_epoch = saved["history"], saved["epoch"]
        best_score = saved["best_score"]
    if arguments.epochs <= start_epoch:
        parser.error("epochs must exceed the resumed epoch number")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    report_path = arguments.output.with_suffix(".json")
    best_checkpoint = None
    if arguments.resume:
        best_checkpoint = saved
        if arguments.resume != arguments.output:
            torch.save(saved, arguments.output)
    for epoch in range(start_epoch + 1, arguments.epochs + 1):
        print(
            f"Epoch {epoch}/{arguments.epochs} ({arguments.history_mode})", flush=True
        )
        loss = train_epoch(
            model, loaders["train"], optimizer, arguments.concept_dropout
        )
        print(f"Training loss {loss:.4f}; evaluating validation split", flush=True)
        validation = evaluate(model, loaders["validation"])
        history.append(
            {"epoch": epoch, "training_loss": loss, "validation": validation}
        )
        print(f"Validation: {json.dumps(validation)}", flush=True)
        score = (
            validation["auroc"]
            if arguments.selection_metric == "auroc"
            else -validation["loss"]
        )
        if score is None:
            parser.error(
                "AUROC needs both validation classes; use --selection-metric loss"
            )
        if not math.isfinite(score):
            message = "validation score is not finite"
            raise ValueError(message)
        if score > best_score:
            best_score, stale_epochs = score, 0
            best_checkpoint = {
                "format_version": 3,
                "epoch": epoch,
                "best_score": best_score,
                "model_state_dict": deepcopy(model.state_dict()),
                "optimizer_state_dict": deepcopy(optimizer.state_dict()),
                "torch_rng_state": torch.get_rng_state(),
                "model_config": model_config,
                "concept_vocab": concept_vocab,
                "input_fields": list(README_FIELDS),
                "feature_names": list(FEATURE_NAMES),
                "history_mode": arguments.history_mode,
                "max_length": arguments.max_length,
                "selection_metric": arguments.selection_metric,
                "seed": arguments.seed,
                "history": deepcopy(history),
                "validation": validation,
                "dataset_dir": str(arguments.dataset_dir.resolve()),
                "max_samples": arguments.max_samples,
                "learning_rate": arguments.learning_rate,
                "concept_dropout": arguments.concept_dropout,
                "batch_size": arguments.batch_size,
            }
            torch.save(best_checkpoint, arguments.output)
        else:
            stale_epochs += 1
        report = {
            "dataset_dir": str(arguments.dataset_dir.resolve()),
            "history_mode": arguments.history_mode,
            "selection_metric": arguments.selection_metric,
            "best_score": best_score,
            "best_epoch": best_checkpoint["epoch"] if best_checkpoint else start_epoch,
            "epochs_run": epoch,
            "max_samples": arguments.max_samples,
            "history": history,
            "test_evaluated": False,
            "best_validation": best_checkpoint["validation"],
            "model_config": model_config,
            "batch_size": arguments.batch_size,
            "max_length": arguments.max_length,
            "learning_rate": arguments.learning_rate,
            "concept_dropout": arguments.concept_dropout,
            "seed": arguments.seed,
            "patience": arguments.patience,
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        if stale_epochs >= arguments.patience:
            print(
                f"Early stopping after {stale_epochs} non-improving epochs", flush=True
            )
            break
    print(f"Best model: {arguments.output}; metrics: {report_path}", flush=True)


if __name__ == "__main__":
    main()
