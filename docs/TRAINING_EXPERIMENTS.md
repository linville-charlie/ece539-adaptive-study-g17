<!-- Author: Aniketh Kancherla -->
# History construction experiment — December 5, 2026

## What changes and why

The seven README inputs and LSTM architecture stay unchanged. This experiment
compares two ways to construct the earlier sequence:

- `mixed`: the existing past-question format. For multi-tag questions, average
  the concept summaries and embed all question tags. This remains the default.
- `target`: use only earlier attempts involving the target concept, retaining
  that concept's own summary instead of averaging it with unrelated concepts.

Both modes append the same current concept summary. Earlier answers must be
available strictly before the current question's presentation. Equal-time answers
are excluded. Correctness labels are never appended to the model inputs. Original
source tags keep different unseen concepts separate even when both embed as zero.
Target-only history may discard useful cross-concept learner context; it is an
experimental alternative, not an assumed improvement. Its runtime prediction path
would need matching per-concept histories before using such a model in the app.
The default app predictor continues to use the unchanged mixed-history format.

The loader caches scaled rows once per learner rather than rebuilding identical
numeric tensors for every training target. For mixed history, source/target tensor
comparisons against the original implementation matched on sampled real learners.
The public `make_samples()` still returns a list; file loading yields samples
one at a time after building the learner's small feature cache.

## Training controls

The CLI now evaluates validation data after each epoch, selects the best validation
AUROC (or lowest loss with `--selection-metric loss`), and supports early stopping
with `--patience`. One Adam optimizer is reused across all epochs. Local format-3
checkpoints include its moments, weights, random state, and selected epoch.
`--resume` restores that selected epoch; it does not pretend that an older
inference-only checkpoint contains optimizer state. Dataset path, vocabulary,
model configuration and training settings must match when resuming.

A JSON report beside the local checkpoint records each epoch's training loss,
validation loss, accuracy, weighted AUROC, Brier score and always-correct accuracy.
Multi-tag weights still sum to one per question. AUROC counts probability ties as
half and is unavailable if validation contains only one class. No test split is
loaded during model selection.

For interrupted work, repeat the original command with `--resume` pointing to its
selected checkpoint and increase `--epochs` to the desired total epoch number.
The JSON report includes later non-improving epochs; the selected checkpoint's
history ends at its selected epoch. Resuming starts there rather than at the last
unsaved optimizer step. New local files remain under ignored `data/` paths.

## Data and comparison settings

The official KT1 archive was resampled using the PR #26 rule: shuffle sorted
learner filenames with seed 539, then select the first 5,000 learners having at
least 20 nonblank answers. The reconstructed counts match the published report:

| Split | Learners | Questions | Targets |
| --- | ---: | ---: | ---: |
| Training | 3,500 | 960,330 | 2,288,412 |
| Validation | 750 | 218,465 | 505,249 |
| Test, held out | 750 | 228,989 | 527,821 |

The concept vocabulary also matches the partner's published checkpoint. Converted
sources are at `data/prepared/ednet-5000-comparison/` and seven-field targets at
`data/prepared/ednet-5000-comparison-targets/`. Test files were prepared for format
consistency but test predictions/metrics are not used in this experiment.

Both comparison runs use seed 539, 32 hidden units, 8-dimensional embeddings,
learning rate 0.001, batch size 256, maximum sequence length 50, CPU and no sample
cap. Both completed two uninterrupted epochs with patience 2. The two modes
therefore have identical training settings; this is not an exact replay of the
partner's five-epoch run, which used batch size 128 and an optimizer restart.

Example command (choose a fresh local output filename):

```sh
PYTHONPATH=src .venv/bin/python -m ece539_adaptive_study_g17.prediction.train_lstm \
  --dataset-dir data/prepared/ednet-5000-comparison-targets \
  --output data/experiments/history-target-20261205.pt \
  --history-mode target --epochs 2 --patience 2 \
  --batch-size 256 --max-length 50 --seed 539 --threads 4
```

Use `--history-mode mixed` with a different output filename for the control.
An old format-2 or partner inference checkpoint cannot be resumed with Adam state;
start fresh when comparing the two modes. No checkpoint or model weights should
be committed or pushed.

## Simple recent-accuracy reference

A separate validation-only reference uses recent error rate, smoothed toward the
training-wide error rate with two prior observations:

```text
predicted_error = (2 * training_error_rate
                   + recent_count * (1 - recent_accuracy)) / (recent_count + 2)
```

The training error rate is 0.339491. `recent_count` is
`min(attempt_count, 50, floor(10 * log10(attempt_count + 1)))`; zero-history cases
therefore use the training error rate. No validation labels fit this rule.
On validation it obtains AUROC 0.6000, log loss 0.6362, Brier score 0.2212, and
accuracy 65.20%. This is one defined heuristic baseline, not a tuned optimum.

The training controls were also exercised with a small 32-target functional run:
early stopping retained epoch 1 after validation AUROC declined at epoch 2, and a
separate continuation restored the saved Adam state. No pytest dependency or new
test files were introduced. These small checks establish functionality, not
performance; the main comparison uses the full prepared train/validation splits.

## Completed validation results

All metrics below use the existing per-question weights. Both trained models
selected epoch 2 by validation AUROC.

| Method | Epoch | Accuracy | AUROC | Binary cross entropy | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always predict correct | — | 66.76% | 0.5000 | — | — |
| Recent-accuracy reference | — | 65.20% | 0.6000 | 0.6362 | 0.2212 |
| Mixed history, existing default | 2 | 68.44% | 0.6486 | 0.6047 | 0.2081 |
| Target-concept history | 2 | 67.69% | 0.6332 | 0.6105 | 0.2107 |

Mixed-history training loss fell from 0.6140 to 0.6071, and its validation AUROC
rose from 0.6446 to 0.6486. Target-only training loss fell from 0.6188 to 0.6136,
and its validation AUROC rose from 0.6296 to 0.6332. Neither run triggered early
stopping within the two-epoch budget. Both selected checkpoints reloaded with
matching model configuration and saved optimizer state.

Keep the existing mixed-history format as the default: target-only history did
not improve this controlled comparison. This result covers one seed and two
epochs, so it does not establish that target-only history can never help. The
partner's published five-epoch validation result (68.53%, AUROC 0.6511) remains a
separate reference because its batch size and optimizer schedule differ.

These runs do not demonstrate 80% accuracy. Next, continue mixed training with
its optimizer state intact and select the epoch using validation AUROC. A small
validation-guided comparison of learning rates and hidden sizes can follow; tune
one setting at a time and keep the test split untouched until choices are fixed.
Do not remove difficult attempts or change labels to inflate accuracy. Since the
app must rank likely mistakes, report AUROC and error-class recall alongside
accuracy. EdNet multiple-choice results do not establish short-answer grading
quality or generalization to entirely new concepts; those require separate
held-out-concept and human-graded short-answer evaluations.

Local detailed reports are `data/experiments/history-mixed-20261205.json` and
`data/experiments/history-target-20261205.json`. New data, model weights and
checkpoints remain ignored local artifacts. No test predictions were generated. The PR contains source code and
documentation; generated datasets and model artifacts remain local.

The later continuation, learning-rate comparison and concept-holdout experiment
are documented in [TRAINING_FOLLOWUP.md](TRAINING_FOLLOWUP.md).
