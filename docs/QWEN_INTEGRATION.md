<!-- Author: Aniketh Kancherla -->
# Qwen integration and model-driven concept selection

This change completes the runtime connection between the UI, trained concept
selector, short-answer generator/grader and saved attempt history. It builds on
UI PR #22 and includes the generation/grading fixes also present in PR #30.
The PR contains production code and this documentation; no new tests, demos,
evaluation scripts, sample datasets, API keys or model weights are included.

## Runtime flow

1. Load the existing seven-input mixed-history LSTM checkpoint once.
2. Read saved attempts and reconstruct the same feature order/scaling as training.
3. Score candidate concepts and return the database ID with the highest predicted
   probability of an incorrect answer. Exact ties favor fewer attempts, then ID.
4. Choose a fact, generate a short-answer question, and grade the learner's answer.
5. Save correctness, timestamp and response duration after grading succeeds, so
   the next selection uses the updated history.

The six numerical inputs are attempt count, average response time, accuracy,
recent average response time, recent accuracy and correct streak. Concept
identity supplies the seventh input through its embedding. LSTM architecture,
training behavior, checkpoint weights and database schema are unchanged.

User-created concepts map to unknown embedding zero. Their database IDs are not
EdNet tag indices, even if numeric values coincide. Each concept keeps its own
history summaries. An explicit source-key mapping can identify imported training
concepts; the normal UI supplies none for new user data.

Past rows are computed before the corresponding answer was available, rather
than using today's final summaries. Presentation time is reconstructed from the
existing answer timestamp and response duration. Answers at or after presentation
are excluded. Replay objects do not modify stored attempts. Lifetime totals use
all available history; sequence rows are bounded by the checkpoint's length.

## Startup and model configuration

The checkpoint search order is:

1. `ECE539_MODEL_PATH`, if configured.
2. The existing app user-data directory's `local_selector.pth`, if present.
3. The source checkout's existing `models/lstm-ednet-5000-5epochs.pt`.

```sh
PYTHONPATH=src python -m ece539_adaptive_study_g17
```

For an external trusted checkpoint:

```sh
ECE539_MODEL_PATH=/absolute/path/to/model.pt \
  PYTHONPATH=src python -m ece539_adaptive_study_g17
```

Feature order, input layout, sequence length, vocabulary indices and weight shapes
must match. Target-only/old input layouts fail clearly. Packaged installations
without the repository's model folder must configure a checkpoint explicitly.
Inference updates the learner's database history, not the checkpoint weights.

The latest UI branch's local model choice, `ministral-3:latest`, is preserved.
Install Ollama and pull that model for local app startup. The generator class also
supports Qwen. To use the existing hosted configuration instead:

```sh
OLLAMA_CLOUD_MODEL=kimi-k2.6:cloud \
  PYTHONPATH=src python -m ece539_adaptive_study_g17
```

Supply `OLLAMA_API_KEY` securely through the environment before launching cloud
mode. Never add it to source files or documentation. Missing checkpoint or model
startup failures stop before opening the UI. The app releases servers it started
and disposes the database engine on exit. Existing UI error types and the missing
model's `model`/`available` attributes are preserved.

## Generation, grading and retries

- Generation preserves requested explanations, calculations, formulas and units.
- Valid questions can be followed by explanation instructions. Exact normalized
  copies of tasks in source **Question**/**Prompt** fields are accepted, including
  imperative tasks. Unrelated statements, multiline replies and verbatim full
  answer leakage are still rejected.
- Grading asks for all explicitly requested parts while accepting concise,
  mathematically equivalent answers and minor spelling differences.
- Malformed/empty service responses become clear, retryable errors. Generation
  no longer returns an answerable `temporary question` placeholder.
- Generation failure disables submission and offers **Retry question**.
- Grading failure preserves the question and typed answer. No attempt is saved
  until grading succeeds. Failed model latency is excluded from response time.
- The active question is cleared only after saving the attempt. The UI's answered
  state prevents repeated successful submissions from writing duplicate attempts.
- Local model-name comparisons use consistent case folding. Missing-model errors
  retain the installed-model list and provide the relevant pull command.

## Evidence collected during development

The development checkout passed **221 offline automated tests**, including actual
Tk widget checks. The added tests, fixtures and demo/evaluation tools remain local
and are deliberately excluded from this PR. This count describes the development
checkout; it is not a claim that those added tests ship in this production PR.

On this exact production PR checkout, **105 existing non-desktop tests passed**.
A separate temporary smoke check also passed the actual Tk widget flow with the
real checkpoint, database and controller. That smoke script is not included.

Functional checks used the existing trained checkpoint, real SQLite tables and
controlled external-model replies. They verified highest-score selection,
unknown-ID handling, causal replay, matching training/runtime feature tensors,
correct/incorrect answer storage, next selection, retries, duplicate prevention,
empty data, and startup failures. Lint, formatting and whitespace checks passed.

Live checks used Ollama cloud's **Kimi K2.6**, not local Qwen or Ministral:

- Generated a Wisconsin-capital question, accepted “The answer is Madison.”,
  rejected a deliberately wrong answer on another question, and saved the two
  attempts before the next real LSTM selection.
- Checked five harder technical tasks with 18 human-authored answer variants:

| Task | Matches against expected labels |
| --- | ---: |
| Bayes/base-rate calculation | 4/4 |
| LSTM forget/input gates | 4/4 |
| Singular normal matrix | 3/3 |
| RC charging | 3/4 |
| Mutual exclusion versus independence | 3/3 |

The initial live behavior matched 15/18 judgments. The final full-coverage run
matched **17/18**, with all five tasks generated. Intermediate runs exposed valid
source-task formats rejected by the old question-mark rule; those failures were
retained in local records and drove the validator changes.

**Known limitation:** the RC question requested both the time-dependent voltage
function and its value at `t = RC`, but the model still accepted an answer giving
only “63.2% of the source voltage.” That answer remains incomplete under the
reference rubric. The failure is not counted as a pass.

The same small set was used to develop the prompt changes. It is not a held-out
benchmark or evidence of 94% general grading accuracy. Offline tests establish
wiring/error behavior, not language understanding. Local Ollama inference and
broader grading quality still need verification on configured machines and
independent human-labeled answers. New-concept prediction remains subject to the
previous unseen-concept limitations.

Credentials were supplied only to running processes. Temporary learner data was
not added to training datasets. No downloaded/generated data, reports, weights,
API keys, testing helpers or new dependencies are part of the PR.
