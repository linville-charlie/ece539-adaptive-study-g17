<!-- Author: Aniketh Kancherla -->
# Preparing the EdNet dataset

The dataset code converts EdNet practice histories into our shared database format
and exports training targets matching the seven inputs in the README. It does not change the app's
concept-and-facts structure.

## Files

| File | Purpose |
| --- | --- |
| `training/records.py` | Define and validate question events; read JSONL and JSON metadata. |
| `training/prepare_ednet.py` | Read CSVs, split learners, write SQLite databases, and save ID maps. |
| `training/prepare_targets.py` | Export the seven README inputs with separate correctness labels. |

The Python files are under `src/ece539_adaptive_study_g17/`.
Each includes Aniketh Kancherla's author tag.

## Run the preparation

Download KT1 and Contents from the [official EdNet repository](https://github.com/riiid/ednet).
Unzip KT1 using your normal archive tool. Put the learner CSV folder under
`data/raw/` and the question metadata at `data/raw/contents/questions.csv`.
The `--kt1-dir` option must point directly to the folder containing `u*.csv` files.
Follow EdNet's usage and attribution terms.
The `data/` folder is ignored by Git.

The existing local sample is already extracted at `data/raw/KT1-1000/`.
Run these commands from the project root, using a new output folder each time:

```sh
PYTHONPATH=src .venv/bin/python -m ece539_adaptive_study_g17.training.prepare_ednet \
  --kt1-dir data/raw/KT1-1000 \
  --questions-csv data/raw/contents/questions.csv \
  --output-dir data/prepared/ednet-1000 --seed 539

PYTHONPATH=src .venv/bin/python -m ece539_adaptive_study_g17.training.prepare_targets \
  --dataset-dir data/prepared/ednet-1000 \
  --output-dir data/prepared/ednet-1000-readme-targets
```

To select 1,000 learners from a larger extracted folder, add `--max-learners 1000`
and `--seed 539` to conversion. Omit the limit to convert all extracted learners.
The archive extraction tool has been removed; dataset sampling happens during
conversion. The original downloaded and prepared local data is preserved.

For a small example, convert `examples/ednet_sample/KT1` with its adjacent
`questions.csv`. Those files are invented examples, not actual EdNet records.

## Saved data

The converted dataset contains:

- One SQLite database per learner under `databases/train`, `validation`, or `test`.
- `train.jsonl`, `validation.jsonl`, and `test.jsonl`, with one source question per line.
- `concept_map.json`, mapping skill tags to database IDs.
- `vocabularies.json`, mapping training concepts to embedding IDs. Zero means unknown.
- `manifest.json`, recording learner membership, counts, exclusions, seed, and timing rules.

Learners are split approximately 70/15/15. A learner cannot appear in two splits.
The database IDs and embedding IDs are separate mappings; do not interchange them.
Only training learners determine the embedding vocabulary.

EdNet skill tags stand in for concepts. The shared Fact and FieldColumn tables
stay empty because EdNet metadata does not supply the study facts or question text.
Users still supply those for the actual application. EdNet's multiple-choice
correctness labels do not establish performance on Qwen-graded short answers.

One multi-tag question stays one JSONL event but creates one Attempt row per tag.
Blank answers and questions without usable tags are excluded and counted, rather
than assigned invented labels or concepts. Invalid columns, values, and timestamps
produce errors. A learner with no usable questions cannot be converted.

## Training targets

The target folder contains three JSONL files, the two ID maps, and a short manifest.
Each target row has:

- `features`: exactly the seven fields listed in the README, including numeric `concept_id`.
- `label_error`: 1 for incorrect, 0 for correct, separate from the features.
- `cold_start`: whether this concept has no available previous attempts.
- `weight`: one divided by the question's tag count, so question weights total one.
- Source, database, and embedding concept IDs, plus learner/interaction IDs.
- The prediction time and `history_end_index` for finding earlier source events.

The seven input fields are:

```text
concept_id, attempt_count, avg_response_time_ms, accuracy,
recent_avg_response_time_ms, recent_accuracy, correct_streak
```

`features.concept_id` is the numeric shared database ID from `concept_map.json`.
The top-level string `concept_id` remains the original EdNet tag for provenance;
`embedding_concept_id` is the separate train-only vocabulary ID. If a model embeds
IDs, use the saved vocabulary consistently rather than assuming these IDs match.
Only the nested `features` object contains the seven requested model inputs.
Labels, weights, learner IDs, and history references are separate training metadata.

All seven fields come from `Concept.get_evaluation_data()`. The ID identifies the
concept; the other six summarize its history. The recent window is
`min(n, 50, floor(10 * log10(n + 1)))`, with integer average response times.
Zero-history concepts keep their numeric ID and have six zero summary values.
`cold_start` and `attempt_count == 0` distinguish missing history from observed
zero accuracy. No extra previous-answer, overall-performance, or timing-gap inputs
are exported.

Only answers available **strictly before** a question's presentation can contribute
to its features. A completion at the exact presentation time is excluded. KT1 does
not provide definitive submission times, so we estimate availability using the
latest `timestamp + elapsed_time` within each solving_id bundle. Excluded rows also
contribute to bundle timing. Equal-time answers retain source CSV order.

To resolve history, load the original learner's source JSONL events in their stored
availability order, then take `events[:history_end_index]`. Keep that source dataset
with the targets. Do not use a learner's final database summary for every past
question: it would include future answers.

## Model integration

This export follows the README, not the older twelve-feature adapter in
`prediction/lstm_data.py`. The twelve-feature exporter and tensor-loading bridge
have been removed. No LSTM code or architecture was changed. The team still needs
to align model input preparation with this agreed seven-field contract before
training; these rows cannot be passed directly to the current twelve-input adapter.
Keep the presentation-time cutoffs when building sequences.

## Local dataset

The seed-539 sample contains 1,000 of the archive's 784,309 learners:

| Split | Learners | Questions | Per-concept targets |
| --- | ---: | ---: | ---: |
| Training | 700 | 97,998 | 235,092 |
| Validation | 150 | 27,947 | 65,521 |
| Test | 150 | 12,729 | 28,024 |

There were 84 exclusions: 26 untagged questions and 58 blank answers.
The full archive has not been converted and no model has been trained here.
The older local exports may contain file hashes and extra metadata. New exports
omit those details; question records, features, labels, and database rows are unchanged.

`joinpath("manifest.json")` means the named file inside a folder. A
`TemporaryDirectory` is a disposable working folder: on failure it is removed;
on success the completed output is moved out first. This prevents incomplete
results from being mistaken for a finished dataset.

The current export is `ednet-1000-readme-targets` (format version 4). Older
`ednet-1000-targets` rows contain six summary fields with a separate concept ID;
the new export includes that numeric ID inside the seven-field `features` object.
The source question records and per-learner databases are unchanged.
