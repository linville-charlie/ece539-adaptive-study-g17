<!-- Author: Aniketh Kancherla -->
# Continued training and unseen concepts — December 5, 2026

## What this experiment answers

Can uninterrupted training or a different learning rate improve the existing
mixed-history LSTM? Can the same seven inputs make useful predictions for concepts
absent from model training? The model architecture and app controller are unchanged.

The experiment runner is
`src/ece539_adaptive_study_g17/training/run_experiments.py`. It creates separate
local datasets and calls the existing trainer. It never edits the original EdNet
source, and never reads the original test events. Generated data, weights, logs
and JSON reports stay under ignored `data/experiments/` paths.

## Full-data continuation

The existing mixed-history epoch-2 checkpoint resumes with its Adam moments and
random state intact, using the same 3,500 training learners and 750 validation
learners. Learning rate remains 0.001, batch size 256, sequence length 50, hidden
size 32 and embedding size 8. Train through epoch 5, stopping after two successive
epochs without better validation AUROC. A selected checkpoint is saved locally;
the app's published model is not replaced.

```sh
PYTHONPATH=src .venv/bin/python -m ece539_adaptive_study_g17.prediction.train_lstm \
  --dataset-dir data/prepared/ednet-5000-comparison-targets \
  --output data/experiments/history-mixed-continued-20261205.pt \
  --resume data/experiments/history-mixed-20261205.pt \
  --history-mode mixed --epochs 5 --patience 2 \
  --batch-size 256 --max-length 50 --seed 539 --threads 4
```

## Small learning-rate comparison

Sample 300 whole training learners and 100 whole validation learners with seed
539, respecting the original learner split. Rebuild the vocabulary using only
these training learners. Compare learning rates 0.0005, 0.001 and 0.002, each from
the same seed and with the same learners, three-epoch budget and model dimensions.
Do not compare their raw accuracy directly against the full-data run: their
learners, training volume and class proportions differ. The selected learning rate
is exploratory and still needs confirmation with full-data training.

```sh
PYTHONPATH=src .venv/bin/python -m ece539_adaptive_study_g17.training.run_experiments \
  --source-dir data/prepared/ednet-5000-comparison \
  --output-dir data/experiments/rates-and-unseen-20261205 \
  --train-learners 300 --validation-learners 100 --epochs 3 --try-id-mask
```

Use a new output folder to repeat the experiment. Existing folders are never
overwritten by the runner.

## Genuine training-concept holdout

Shuffle the sampled training concepts with seed 539 and reserve 20% before
examining validation outcomes. Remove every training question involving any
reserved concept, including mixed-tag questions. Rebuild the history features
from the remaining events, and rebuild the embedding vocabulary from remaining
training tags. Removing just target rows would leak reserved concepts through
history, so that shortcut is not used.

Train a fresh model with the exploratory winning learning rate. Validation
retains its real chronological history; previous answers are available only
strictly before a target's presentation. Unknown concepts map to embedding ID
zero, while their real histories remain separate by source tag. The zero
embedding supplies no learned concept identity; predictions can still use the
six numerical summaries and preceding learner context.

Serving must apply the checkpoint's saved vocabulary and map new user concepts
to zero. Raw database IDs are not interchangeable with EdNet embedding indices;
reusing a numeric value can assign an unrelated learned tag. This experiment uses
the correct vocabulary mapping in the dataset loader; it does not implement the
app controller or its database-to-model adapter.

Report these groups separately:

- Known concepts: represented in gradient training.
- Unseen concepts: absent from the training vocabulary, including any naturally
  missing tags as well as the deliberately reserved ones.
- Unseen, cold: the learner has no earlier available attempt on that concept.
- Unseen, practiced: the learner has earlier available attempts, but the model
  never trained on that concept.

The 100 validation learners used for model selection are not a final evaluation.
A further 100 learners from the unused original validation pool form a separate
evaluation cohort. Their labels do not choose a learning rate, epoch or threshold.
This cohort still comes from EdNet; it is not an external-domain dataset, and the
original test split remains untouched. This reservation applies to the small
holdout experiments; the separate full-data continuation still selects epochs on
all 750 original validation learners. The holdout models start fresh and do not
inherit the full-data model's weights. Results are descriptive for one seed and
one chosen set of reserved tags, not a guarantee for arbitrary new subjects.

For this seed, the control has 111,436 training questions and 266,791 targets.
Removing questions touching the 37 reserved tags leaves 69,037 training questions
and 122,926 targets. Three additional tags disappear because every occurrence
coincides with a reserved tag: the held-out model learns 148 of the original 188
tags. Thus 40 tags are absent from training: 36 appear in selection validation
and 38 in the reserved evaluation cohort. Selection validation contains 17,740 questions and 41,052 targets, including
9,271 unknown-ID targets. All 300 training learners retain at least one question.
The reserved cohort contains 27,393 questions and 69,301 targets, including
15,906 unseen targets (1,586 cold and 14,320 practiced).

## Training with hidden concept IDs

After the initial unseen-concept result showed little accuracy gain over its
baseline, an additional exploratory run hides a target's concept ID on 20% of
training examples. Matching occurrences of that ID in earlier history are hidden
too. All six numerical summaries and all labels remain unchanged. Validation and
app prediction apply no random masking. The default is zero masking, so existing
training behavior and architecture remain available unchanged.

`--concept-dropout 0.2` enables this in the trainer. Checkpoints record the rate
and require the same rate when resuming; older checkpoints default to zero. The
runner's optional `--try-id-mask` flag adds this comparison after the original
holdout run, using the same three-epoch budget and selected learning rate. This
rate is chosen from the small control cohort, not the full-data continuation.

The additional model uses the same reserved evaluation cohort as the first
holdout model. This is an adaptive follow-up after examining the first model,
not a new untouched test. A convincing improvement still needs replication with
another concept split/seed and eventual evaluation on the original test split.

## Metrics and limitations

The trainer reports weighted AUROC, cross entropy, accuracy and Brier score. It
also reports error recall (fraction of actual mistakes caught) and error precision
(fraction of predicted mistakes that were actual mistakes), using probability
0.5 as a fixed threshold. Multi-tag question weights still sum to one. Accuracy
is always compared with the cohort's always-correct baseline. AUROC needs both
classes; recall or precision is unavailable when its denominator is zero.

The controller ranks error probabilities. Its highest-ranked concept may still
have probability below 0.5, so fixed-threshold recall is a diagnostic rather than
the selector's decision rule. Observational EdNet logs also cannot establish that
the chosen concept was truly the best among all unasked concepts: their immediate
outcomes were not observed.

A different dataset is optional, not required to hold concepts out properly.
Cross-dataset evaluation additionally changes subject matter, response-time
measurement and labels, so it answers a broader transfer question. No question
text or answer text is an input to this LSTM. Neither EdNet training nor this
holdout evaluates whether Qwen grades real short answers correctly. That requires
human-labeled short answers evaluated independently of the concept selector.

## Results

### Full-data continuation results

The selected checkpoint is epoch 5. All epochs use the same 750 validation
learners, containing 218,465 questions and 505,249 targets. Always-correct
accuracy is 66.76%. Epochs 1–2 are the earlier control; epochs 3–5 continue its
optimizer state.

| Epoch | Training loss | Validation accuracy | Validation AUROC | Validation cross entropy |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.6140 | 68.29% | 0.6446 | 0.6067 |
| 2 | 0.6071 | 68.44% | 0.6486 | 0.6047 |
| 3 | 0.6056 | 68.44% | 0.6500 | 0.6036 |
| 4 | 0.6046 | 68.56% | 0.6514 | 0.6025 |
| 5 | 0.6038 | 68.60% | 0.6520 | 0.6019 |

Relative to epoch 2, epoch 5 improves accuracy by 0.17 percentage points and AUROC
by 0.0034. Validation Brier score improves from 0.2081 to 0.2070. No early stop
was triggered: validation AUROC improved at every epoch. This is a modest gain,
not evidence that continuing indefinitely will reach 80%.

The partner's published five-epoch validation result (68.53%, AUROC 0.6511) uses
a different batch size and optimizer schedule. These close values are separate
references, not evidence of a statistically meaningful improvement over that run.

Reloading epoch 5 and recomputing validation reproduced the reported accuracy,
AUROC and loss. At probability 0.5, error recall is 16.59% and error precision is
60.05%; these describe a fixed threshold rather than the controller's ranking
rule. The saved optimizer state is present and the checkpoint can be continued.

Detailed local report: `data/experiments/history-mixed-continued-20261205.json`.
Reload diagnostics: `data/experiments/history-mixed-continued-evaluation-20261205.json`.


### Small learning-rate results

All three selected epoch 3. The common always-correct accuracy was 63.33%.
These results use 300 training and 100 selection learners, not the full dataset.

| Learning rate | Accuracy | AUROC | Cross entropy | Error recall at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| 0.0005 | 64.57% | 0.6076 | 0.6390 | 16.56% |
| 0.001 | 64.95% | 0.6106 | 0.6378 | 17.22% |
| 0.002 | 64.97% | 0.6155 | 0.6356 | 18.91% |

Learning rate 0.002 is the best of these three under a three-epoch budget. A larger
rate can simply learn faster early on; this does not establish its eventual
advantage after convergence or on the full dataset. Keep the published default
0.001 until a comparable full-data run confirms the change.

### Reserved evaluation cohort

Both holdout models selected epoch 3 using the separate selection cohort. These
are predictions on the additional 100 learners, with no threshold fitting.
"ID mask" means the single 20% training-masking candidate, not random masking
during evaluation. Each row has its own always-correct baseline.

| Group | Targets | Always correct | Original accuracy | Original AUROC | ID mask accuracy | ID mask AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 69,301 | 66.86% | 67.45% | 0.6059 | 67.37% | 0.6063 |
| Known | 53,395 | 66.36% | 67.06% | 0.6087 | 66.99% | 0.6089 |
| Unseen | 15,906 | 68.92% | 69.04% | 0.5919 | 68.95% | 0.5928 |
| Unseen, cold | 1,586 | 60.21% | 60.81% | 0.5638 | 60.44% | 0.5639 |
| Unseen, practiced | 14,320 | 70.34% | 70.37% | 0.5831 | 70.33% | 0.5841 |

The original model's unseen accuracy is only 0.11 percentage points above its
always-correct baseline. Its unseen error recall is 5.80% at probability 0.5;
masking gives 5.88%. Masking raises unseen AUROC by only 0.0009 and reduces
accuracy. This is no convincing improvement, so masking remains off by default.
Cold unseen AUROC near 0.564 also indicates weak ranking, rather than successful
transfer to arbitrary new concepts. None of these results establishes 80%
accuracy or real short-answer grading quality.

The data audit confirmed that no reserved tag survives in training and that the
100 evaluation learners overlap neither the 300 training learners nor the 100
selection learners. All raw/converted datasets were preserved.

Detailed local results: `data/experiments/rates-and-unseen-20261205/summary.json`.
The PR includes source code and documentation only. New weights, checkpoints
and generated data remain local and excluded from Git.


## Verification and next decision

The actual training runs, saved-model reloads, optimizer restoration and data audit
completed successfully. Ruff checks and formatting passed for the changed Python
files. No new test files or dependencies were added. The original test events were
not read in these experiments.

Keep the existing seven fields, LSTM dimensions and default training settings.
The next controlled training comparison would confirm learning rate 0.002 on the
full data. Improving real-app transfer also requires real short-answer interaction
logs and a separate human-labeled check of the language model's grading. These
experiments do not justify promising 80% accuracy or deploying the local models
as a proven solution for arbitrary new concepts.
