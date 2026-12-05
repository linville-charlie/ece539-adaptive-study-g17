#   539g17 Adaptive Study Integration Project
#   Copyright (C) 2026 A. Kancherla, C. Linville, Q. Schultz, E. Wulf.
#   SPDX-License-Identifier: AGPL-3.0-or-later
# Author: Aniketh Kancherla
"""Run small learning-rate and unseen-concept comparisons without changing the app.

Use separate learners for training and validation, never the test split. Results
are exploratory validation results, not a final test or short-answer evaluation.
All generated datasets, logs and weights belong in the ignored data directory.
"""

import argparse
import json
import subprocess
import sys
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from random import Random
from shutil import copyfile

import torch

from ece539_adaptive_study_g17.prediction.lstm_data import collate_samples
from ece539_adaptive_study_g17.prediction.lstm_model import LSTMErrorModel
from ece539_adaptive_study_g17.prediction.train_lstm import StudyDataset, evaluate

from .prepare_targets import prepare_targets
from .records import read_json, save_json

BATCH_SIZE = 256


def prepare_subset(  # noqa: PLR0915 -- Keep dataset preparation in reading order.
    source_dir: Path, output_dir: Path, settings: dict
) -> Path:
    """Copy whole sampled learners and rebuild inputs after removing held-out facts.

    A training question touching any held-out concept is removed entirely. Merely
    dropping its target row would leak that concept through earlier history.
    Validation keeps all original events: earlier completed attempts are legitimate
    learner history at prediction time, even for an unseen training concept.
    """
    output_dir.mkdir(parents=True, exist_ok=False)
    original = read_json(source_dir.joinpath("manifest.json"))
    selected = {}
    for split in ("train", "validation"):
        learners = list(original["learners"][split])
        Random(settings["seed"]).shuffle(learners)
        count = settings[f"{split}_learners"]
        if not 1 <= count <= len(learners):
            message = f"invalid {split} learner count: {count}"
            raise ValueError(message)
        selected[split] = set(learners[:count])

    # Choose tags without inspecting validation outcomes or concept difficulty.
    train_concepts = set()
    with source_dir.joinpath("train.jsonl").open() as source:
        for line in source:
            event = json.loads(line)
            if event["learner_id"] in selected["train"]:
                train_concepts.update(event["concept_ids"])
    shuffled_concepts = sorted(train_concepts)
    Random(settings["seed"]).shuffle(shuffled_concepts)
    holdout_count = int(len(shuffled_concepts) * settings["holdout_fraction"])
    held_out = set(shuffled_concepts[:holdout_count])

    manifest = {"learners": {}, "interaction_counts": {}, "settings": settings}
    manifest["held_out_concepts"] = sorted(held_out)
    remaining_train_concepts = set()
    for split in ("train", "validation"):
        learner_ids = []
        question_count = 0
        with (
            source_dir.joinpath(f"{split}.jsonl").open() as source,
            output_dir.joinpath(f"{split}.jsonl").open("w") as destination,
        ):
            for line in source:
                event = json.loads(line)
                learner_id = event["learner_id"]
                if learner_id not in selected[split]:
                    continue
                if split == "train":
                    if held_out.intersection(event["concept_ids"]):
                        continue
                    remaining_train_concepts.update(event["concept_ids"])
                if not learner_ids or learner_ids[-1] != learner_id:
                    learner_ids.append(learner_id)
                destination.write(line)
                question_count += 1
        manifest["learners"][split] = learner_ids
        manifest["interaction_counts"][split] = question_count

    if not remaining_train_concepts or not manifest["interaction_counts"]["validation"]:
        message = "subset has no training concepts or validation questions"
        raise ValueError(message)
    # Do not even read the original test events. Its untouched evaluation stays final.
    output_dir.joinpath("test.jsonl").touch()
    manifest["learners"]["test"] = []
    manifest["interaction_counts"]["test"] = 0
    manifest["source_dataset"] = str(source_dir.resolve())
    save_json(output_dir.joinpath("manifest.json"), manifest)
    save_json(
        output_dir.joinpath("concept_map.json"),
        read_json(source_dir.joinpath("concept_map.json")),
    )
    vocabulary = {}
    for index, concept_id in enumerate(sorted(remaining_train_concepts), start=1):
        vocabulary[concept_id] = index
    save_json(output_dir.joinpath("vocabularies.json"), {"concepts": vocabulary})
    targets_dir = output_dir.with_name(output_dir.name + "-targets")
    prepare_targets(output_dir, targets_dir)
    return targets_dir


def prepare_evaluation_cohort(
    source_dir: Path, holdout_dir: Path, output_dir: Path, settings: dict
) -> Path:
    """Reserve additional validation learners never used to select a model or rate.

    Keep the holdout model's vocabulary exactly. These learners come from the
    original validation pool; the original test split remains unread.
    """
    original = read_json(source_dir.joinpath("manifest.json"))
    holdout = read_json(holdout_dir.joinpath("manifest.json"))
    used_learners = set(holdout["learners"]["validation"])
    available = sorted(set(original["learners"]["validation"]) - used_learners)
    Random(settings["seed"]).shuffle(available)
    count = settings["validation_learners"]
    if len(available) < count:
        message = "not enough unused validation learners for an evaluation cohort"
        raise ValueError(message)
    chosen = set(available[:count])
    output_dir.mkdir(parents=True, exist_ok=False)
    learners = []
    question_count = 0
    with (
        source_dir.joinpath("validation.jsonl").open() as source,
        output_dir.joinpath("validation.jsonl").open("w") as destination,
    ):
        for line in source:
            event = json.loads(line)
            learner_id = event["learner_id"]
            if learner_id not in chosen:
                continue
            if not learners or learners[-1] != learner_id:
                learners.append(learner_id)
            destination.write(line)
            question_count += 1
    for split in ("train", "test"):
        output_dir.joinpath(f"{split}.jsonl").touch()
    save_json(
        output_dir.joinpath("manifest.json"),
        {
            "learners": {"train": [], "validation": learners, "test": []},
            "interaction_counts": {"train": 0, "validation": question_count, "test": 0},
            "purpose": "evaluation only; unused validation learners",
            "training_source": str(holdout_dir.resolve()),
        },
    )
    for name in ("concept_map.json", "vocabularies.json"):
        copyfile(holdout_dir.joinpath(name), output_dir.joinpath(name))
    targets_dir = output_dir.with_name(output_dir.name + "-targets")
    prepare_targets(output_dir, targets_dir)
    return targets_dir


def train_run(
    targets_dir: Path, output: Path, learning_rate: float, settings: dict
) -> dict:
    """Run the same public trainer for each learning rate, with a separate log."""
    command = [
        sys.executable,
        "-m",
        "ece539_adaptive_study_g17.prediction.train_lstm",
        "--dataset-dir",
        str(targets_dir),
        "--output",
        str(output),
        "--learning-rate",
        str(learning_rate),
        "--epochs",
        str(settings["epochs"]),
        "--batch-size",
        str(BATCH_SIZE),
        "--max-length",
        "50",
        "--history-mode",
        "mixed",
        "--patience",
        "2",
        "--seed",
        str(settings["seed"]),
        "--threads",
        "2",
        "--concept-dropout",
        str(settings.get("concept_dropout", 0.0)),
    ]
    print(f"Training {output.stem}, learning rate {learning_rate}", flush=True)
    with output.with_suffix(".log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = read_json(output.with_suffix(".json"))
    print(json.dumps(report["best_validation"]), flush=True)
    return report


def selected_batches(dataset: StudyDataset, group: str) -> Iterator[tuple]:
    """Separate unknown IDs and zero/practiced history without looking at labels."""
    pending = []
    for sample in dataset:
        unseen = sample.concept_id == 0
        cold = sample.features[-1, 0].item() == 0
        include = (
            group == "all"
            or (group == "known" and not unseen)
            or (group == "unseen" and unseen)
            or (group == "unseen_cold" and unseen and cold)
            or (group == "unseen_practiced" and unseen and not cold)
        )
        if include:
            pending.append(sample)
        if len(pending) == BATCH_SIZE:
            yield collate_samples(pending)
            pending = []
    if pending:
        yield collate_samples(pending)


def evaluate_unseen(checkpoint_path: Path, targets_dir: Path) -> dict:
    """Use the selected model unchanged; all untrained concepts map to ID zero."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = LSTMErrorModel(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    dataset = StudyDataset(
        targets_dir,
        "validation",
        max_length=checkpoint["max_length"],
        history_mode=checkpoint["history_mode"],
    )
    if dataset.concept_vocab != checkpoint["concept_vocab"]:
        message = "evaluation vocabulary does not match the trained checkpoint"
        raise ValueError(message)
    results = {}
    for group in ("all", "known", "unseen", "unseen_cold", "unseen_practiced"):
        batches = iter(selected_batches(dataset, group))
        first = next(batches, None)
        if first is None:
            results[group] = {"target_count": 0}
            continue
        # Include the peeked batch again; evaluate() handles metrics and weights.
        results[group] = evaluate(model, chain([first], batches))
    return results


def main() -> None:
    """Compare rates on the same learners, then train a concept-holdout model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-learners", type=int, default=300)
    parser.add_argument("--validation-learners", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=539)
    parser.add_argument(
        "--try-id-mask",
        action="store_true",
        help="Also compare training with 20 percent concept-ID masking",
    )
    arguments = parser.parse_args()
    settings = {
        "train_learners": arguments.train_learners,
        "validation_learners": arguments.validation_learners,
        "seed": arguments.seed,
        "epochs": arguments.epochs,
        "holdout_fraction": 0.0,
    }
    if settings["epochs"] < 1:
        parser.error("epochs must be positive")
    original = read_json(arguments.source_dir.joinpath("manifest.json"))
    if not 1 <= arguments.train_learners <= len(original["learners"]["train"]):
        parser.error("choose a positive training count within the available learners")
    if (
        not 1
        <= 2 * arguments.validation_learners
        <= len(original["learners"]["validation"])
    ):
        parser.error(
            "reserve equal, nonempty learner groups for selection and evaluation"
        )
    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    targets_dir = prepare_subset(
        arguments.source_dir, arguments.output_dir.joinpath("control"), settings
    )
    reports = {}
    for learning_rate in (0.0005, 0.001, 0.002):
        output = arguments.output_dir.joinpath(f"rate-{learning_rate}.pt")
        reports[str(learning_rate)] = train_run(
            targets_dir, output, learning_rate, settings
        )
        save_json(arguments.output_dir.joinpath("learning-rates.json"), reports)
    best_rate = max(reports, key=lambda rate: reports[rate]["best_score"])
    settings = dict(settings, holdout_fraction=0.2)
    holdout_dir = prepare_subset(
        arguments.source_dir, arguments.output_dir.joinpath("holdout"), settings
    )
    holdout_output = arguments.output_dir.joinpath("holdout.pt")
    holdout_report = train_run(holdout_dir, holdout_output, float(best_rate), settings)
    evaluation_dir = prepare_evaluation_cohort(
        arguments.source_dir,
        arguments.output_dir.joinpath("holdout"),
        arguments.output_dir.joinpath("evaluation"),
        settings,
    )
    results = {
        "settings": settings,
        "selected_learning_rate": float(best_rate),
        "learning_rate_reports": reports,
        "holdout_training": holdout_report,
        "holdout_validation": evaluate_unseen(holdout_output, holdout_dir),
        "independent_evaluation": evaluate_unseen(holdout_output, evaluation_dir),
        "test_evaluated": False,
        "limitations": (
            "One seed, small learner subset, validation only; not short-answer grading."
        ),
    }
    if arguments.try_id_mask:
        masked_output = arguments.output_dir.joinpath("holdout-id-mask.pt")
        results["id_mask_training"] = train_run(
            holdout_dir,
            masked_output,
            float(best_rate),
            dict(settings, concept_dropout=0.2),
        )
        results["id_mask_independent_evaluation"] = evaluate_unseen(
            masked_output, evaluation_dir
        )
    save_json(arguments.output_dir.joinpath("summary.json"), results)
    print(json.dumps(results["holdout_validation"], indent=2), flush=True)


if __name__ == "__main__":
    main()
