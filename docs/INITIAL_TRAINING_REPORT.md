<!-- Author: Aniketh Kancherla -->
# Initial LSTM training report

Author: Aniketh Kancherla  
Run date: December 2, 2026

## Purpose and integration

This run checked that the EdNet extractor's output can train Charlie's updated
LSTM. Team main was pulled through commit `881ef68`. His merged `lstm_data.py`
and `lstm_model.py` were kept unchanged.

The integration in `prediction/train_lstm.py` supplies a reusable DataLoader around
Charlie's `load_samples()`, checks input metadata, runs training and validation,
and saves a checkpoint. It uses the existing training/validation learner splits
and saved train-only concept vocabulary. Each epoch reopens the data files.

The input contract is the seven README fields: concept ID, attempt count, average
response time, accuracy, recent average response time, recent accuracy, and correct
streak. The concept ID is embedded; the other six fields are numeric sequence
inputs. Times and counts use the existing logarithmic scaling.

Historical answers must be available strictly before question presentation.
Correctness labels stay separate from model inputs. Multi-tag questions create
multiple targets with weights totaling one per source question. Charlie's loader
averages the historical summary values across a past question's tags and embeds
those tags; the current target uses its own concept summary and ID.

## Dataset

This is a seeded 1,000-learner subset, not the full EdNet archive.

| Split | Learners | Source questions | Concept targets |
| --- | ---: | ---: | ---: |
| Training | 700 | 97,998 | 235,092 |
| Validation | 150 | 27,947 | 65,521 |
| Test | 150 | 12,729 | 28,024 |

The run used every target in the prepared training and validation splits, with
no sample cap. Test learners were not used. Conversion excluded 26 untagged rows
and 58 blank answers. The source data and target export remain local under
`data/prepared/` and are ignored by Git.

## Run settings

| Setting | Value |
| --- | --- |
| Epochs | 1 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Maximum sequence length, including target | 50 |
| Hidden size | 32 |
| Embedding size | 8 |
| Concept embedding slots, including unknown/padding | 189 |
| Random seed | 539 |
| Device | CPU |
| Checkpoint format | 2 |

Command used:

```sh
PYTHONPATH=src .venv/bin/python -m ece539_adaptive_study_g17.prediction.train_lstm \
  --dataset-dir data/prepared/ednet-1000-readme-targets \
  --output data/models/lstm-ednet-baseline-20261202.pt \
  --epochs 1 --batch-size 128 --max-length 50
```

Use a new output filename when repeating the command. The trainer refuses to
overwrite an existing checkpoint. Seeded sampling and training support repeatable
runs; exact floating-point results can vary with hardware and software versions.

## Results

Loss is weighted binary cross-entropy on the incorrect-answer label. Accuracy
uses an error-probability threshold of 0.5. Per-tag weights give each original
question a total weight of one.

| Measure | Value |
| --- | ---: |
| Training loss | 0.617237 |
| Validation loss | 0.561663 |
| Validation accuracy | 72.4821% |
| Always predict correct: validation accuracy | 72.3906% |
| Constant training-error-rate predictor: validation loss | 0.596090 |

The constant error predictor uses the training split's weighted error rate,
0.330354, without fitting anything on validation outcomes. The always-correct
reference simply predicts that every validation response will be correct.

Validation accuracy is only about 0.09 percentage points above that majority
reference. Validation loss is lower than the constant-probability reference,
showing a useful initial probability-prediction result. These metrics do not
establish that concept selection improves learning.

## Saved artifact and verification

Local checkpoint: `data/models/lstm-ednet-baseline-20261202.pt`.

It contains the model weights, model configuration, concept vocabulary, input field
order, sequence policy, maximum length, run settings, training loss, and validation
metrics. It was reloaded successfully and produced prediction probabilities.
The binary checkpoint is ignored by Git and is not included in this code push.
It does not contain optimizer state, so the CLI starts a fresh model rather than
resuming this run.

Before the baseline, the raw example CSVs completed the database → extractor →
merged loader path, and a limited two-epoch run confirmed training/checkpoint
saving. Lint, formatting, and diff checks passed. No test files were changed and
no pytest dependency was installed.

## Limitations and next steps

This was one baseline epoch, with default model dimensions and a fixed learner
order. It was not a hyperparameter search or a final evaluation. EdNet uses
multiple-choice response histories; transfer to user-created concepts and
Qwen-graded short answers has not been measured. Ranking concepts by predicted
error and measuring learning gains remain separate evaluations.

Next, compare additional epoch counts using validation loss, keep the same learner
splits and vocabulary, and choose a final configuration before evaluating the
held-out test split. Keep the majority/constant-probability references when
reporting results. See [TRAINING_DATA.md](TRAINING_DATA.md#train-the-lstm) for
preparation, training, and checkpoint-loading instructions.
