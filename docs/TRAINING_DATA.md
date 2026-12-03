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

## Train the LSTM

The LSTM now accepts the README inputs: the six numeric summaries at each sequence
step and the concept ID through a train-only embedding. IDs are categorical; their
numeric size does not mean that one concept is harder than another. Response times
are scaled with `log1p(milliseconds / 1000)` and counts with `log1p(count)`. Accuracy
values stay between zero and one. No label, extra subject input, or target answer
is added to the numeric inputs.

`StudyDataset` reads the seven-field target export and its original source events.
Its sequence contains previous question-time summaries whose answers were
available strictly before the current question, followed by the current concept
summary. For a multi-tag past question, Charlie's adapter averages the six summary
values across its tags and embeds all its tag IDs. The current target retains its
own concept summary and ID. The sequence length defaults to 50, including the current row.
Cold starts have a single row. The original source files supply availability
because the target export stores presentation times and safe history references.

From the repository root, start training with:

```sh
PYTHONPATH=src .venv/bin/python -m ece539_adaptive_study_g17.prediction.train_lstm \
  --dataset-dir data/prepared/ednet-1000-readme-targets \
  --output data/models/lstm-readme.pt \
  --epochs 10 --batch-size 32 --max-length 50
```

The command trains on `train`, evaluates on `validation`, and saves a checkpoint.
Test learners remain held out. The output filename must not already exist.
The default device is CPU; `--device` selects another device supported by your
PyTorch installation. If the dataset was copied from another computer, supply
`--source-dir` pointing to the converted source dataset containing the three source
JSONL files and its manifest. Keep `num_workers=0` if making your own DataLoader;
this simple streaming dataset starts a fresh pass each epoch. The wrapper calls
Charlie's merged `load_samples()` directly; it does not replace the model or build
a competing sequence format. His loader holds samples for one learner in memory.

For a quick connection check, add `--epochs 2 --max-samples 32 --max-length 8` and
use a different output name. The sample cap applies to both train and validation.
This is a small prefix of each split, not a representative model evaluation.
The old twelve-input checkpoint and Python sample-building API are incompatible
with this seven-field version. The updated teammate checks on main describe the current six-summary adapter.
No test files were changed and no pytest dependency was installed here.

A checkpoint contains weights, model configuration, vocabulary, input field order,
sequence length, training losses, and validation metrics. It does not include the
optimizer state for resuming training. Reload a checkpoint you created with:

```python
import torch
from ece539_adaptive_study_g17.prediction.lstm_model import LSTMErrorModel

checkpoint = torch.load("data/models/lstm-readme.pt", map_location="cpu", weights_only=True)
model = LSTMErrorModel(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

Use its saved concept vocabulary and the same `feature_row` scaling for inference.
Unknown concepts map to zero. App controllers and the study UI are not needed for
this training command. Runtime controller integration remains separate work.

## Local dataset

The seed-539 sample contains 1,000 of the archive's 784,309 learners:

| Split | Learners | Questions | Per-concept targets |
| --- | ---: | ---: | ---: |
| Training | 700 | 97,998 | 235,092 |
| Validation | 150 | 27,947 | 65,521 |
| Test | 150 | 12,729 | 28,024 |

There were 84 exclusions: 26 untagged questions and 58 blank answers.
The full archive has not been converted. Training uses the prepared 1,000-learner
subset; the baseline below covers that subset's complete training and validation
splits. It does not establish performance on the full EdNet archive or short answers.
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

## Latest integration and baseline — December 2, 2026

Pulled team main through `881ef68` (including Charlie's `lstm-six` update and the
completed database controller). The teammate's `lstm_data.py` and `lstm_model.py`
are kept unchanged. `StudyDataset` in `train_lstm.py` connects the extractor's files
to his `load_samples()` and reopens them each epoch. The training command adds
metadata checks, progress reporting, validation, and checkpoint saving. Previous
local integration work was backed up before pulling the newer model.

The latest raw-CSV example completed the full database → extractor → teammate
loader path. A two-epoch smoke run also saved a reloadable checkpoint. One complete
baseline epoch then ran with seed 539, batch size 128, maximum sequence length 50,
and no sample cap:

| Measure | Result |
| --- | ---: |
| Training concept targets | 235,092 |
| Validation concept targets | 65,521 |
| Weighted training loss | 0.6172 |
| Weighted validation loss | 0.5617 |
| Weighted validation accuracy | 72.48% |
| Always-correct validation accuracy | 72.39% |
| Constant training-error-rate validation loss | 0.5961 |

The checkpoint is `data/models/lstm-ednet-baseline-20261202.pt`. Its weights were
reloaded successfully for prediction. Metrics weight each source question equally
across its tags. Validation accuracy is only slightly above the majority baseline;
this is a working initial model, not a tuned final result. The lower validation
log loss is encouraging, but short-answer transfer and concept-ranking quality
remain unevaluated. Test learners were not used for this run. No test files were
changed and no pytest dependency was installed.

Checkpoint format 2 records Charlie's merged sequence policy. Start a fresh run
using the command above to try additional epochs; checkpoints do not store
optimizer state, so the command does not resume the baseline automatically.

For the run settings, measured results, baseline comparisons, and limitations, see
[the initial training report](INITIAL_TRAINING_REPORT.md).
