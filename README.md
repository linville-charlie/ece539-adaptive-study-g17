# ece539-adaptive-study-g17

ECE 539 Team G17 integration project: adaptive study question selection and
generation.

## Project TODOs

### Design and Preparatory Work (Nov. 1 - Nov. 8)

- [X] Determine input data format
- [X] Assemble training, testing, and evaluation datasets
- [X] Prepare compute for training
- [X] Identify backup compute
- [X] Design non-neural components

### Main Development (Nov. 9 - Nov. 22)

- [ ] Develop non-neural components
- [ ] Write unit tests for components
- [X] Train primary model

### Integration and Testing (Nov. 23 - Nov. 29)

- [ ] Smoke testing
- [ ] Write and run integration tests

### Presentation & Final Report Preparation (Nov. 30 - Dec. 6)

- [ ] Prepare and practice presentation
- [ ] Create presentation slide deck
- [ ] Create final report

## Concepts and Question Generation

Install [Ollama](https://ollama.com/download) and run
`ollama pull ministral-3:latest` once on the computer running the app (the
current UI default). The app starts the local Ollama server when needed and stops
it on exit if it started it. An
already-running Ollama server is left running.

To use Kimi K2.6 through Ollama's hosted API, set `OLLAMA_API_KEY` and
`OLLAMA_CLOUD_MODEL=kimi-k2.6:cloud`. The app then uses the hosted model
without starting a local Ollama server. Set the API key in the environment
before launching the app; it is not stored in the project.

The User is expected to input various 'concepts' they wish to study into the
project. Each concept is an entry in a user-defined 'field', or a table of
entries with a specific, user-defined schema. Concepts represent linked data;
this could be the declensions of a noun in various numbers/cases/etc. that the
user wishes to practice; or a collection of names, faces, and other associated
information that a teacher or new employee wishes to learn rapidly; or just a
term-definition pair.

An artificial neural network then makes its best guess as to which concept the
user is least likely to have learned (i.e., least likely to get a question on it
right), and provides the information to a process involving small language
model to generate a question around.

## ANN Input Data

The following data will be provided to the model.

### Input Data

- **`concept_id`** — A numeric identifier for a concept
- **`attempt_count`** — Number of previous attempts on that concept.
- **`avg_response_time_ms`** — Average response time for that concept.
- **`accuracy`** — Overall historical accuracy for that concept.
- **`recent_avg_response_time_ms`** — Average response time over _recent_ attempts.
- **`recent_accuracy`** — Accuracy over the most _recent_ attempts.
- **`correct_streak`** — Number of consecutive correct responses for the
  concept.

#### Additional training data

The following data may be used during training, but will otherwise not be given
to the model.

- **`learner_id`** — Allows for training to keep track of multiple learners.
- **`timestamp`** — The timestamp data used to calculate some of the above
  features.
- **`response_time`** — Response time data extracted to calculate some of the
  above features.
- **`correct`** — Accuracy data  extracted to calculate some of the above
  features.

'Recent' is defined to be the `floor(10*log(skill_attempt_count+1))` most recent
instances of the question being asked, or the most recent 50 times. [1]

## Project Architecture Notes

- Database - hold concepts, IDs, terms, users, timestamp, right/wrong. Scores
  will then be stored in the database - figure out how to combine score, streak,
  and when the question was last asked.
- Our model - our model chooses the next concept ID, based on the history of
  each concept.
- A non-neural process chooses the fact for the question from each concept.
- Qwen - generates text for the chosen question and determines if the answer is
  correct or incorrect. Tell which type of question we want.
  - Language model will help determine if the user input for the answer to the
    question is close enough to the given question's correct answer. The language
    model will say yes or no to if the question was correct.
- **Update step** - update the score and history data. Timestamp, how many times
  it's correct, etc. (Total times seen, Total times right, Right in the past
  "100" times asked, Time last seen, Time spent on the question??)

--------------------------------------------------------------------------------

1. This provides for 125,891 asks about a concept before the definition changes;
    or 12,589,254,116 if the last 100 results are considered instead.

## Training dataset preparation

Dataset organization and conversion (Aniketh Kancherla): see
[TRAINING_DATA.md](docs/TRAINING_DATA.md) for EdNet downloads, shared SQLite
storage, learner splits, and the seven-field README target export with separate labels
and safe history cutoffs.

Training can run independently of the app controllers. See the training command in
[TRAINING_DATA.md](docs/TRAINING_DATA.md#train-the-lstm).

The first full-subset training run is documented in
[INITIAL_TRAINING_REPORT.md](docs/INITIAL_TRAINING_REPORT.md). The final EdNet
comparison is in [TRAINING_DATA.md](docs/TRAINING_DATA.md).

## Trained selector and short-answer integration

The study loop now uses the existing seven-input LSTM to select a concept, then
generates and grades a short-answer question and records the attempt. New user
concepts use the unknown embedding with separate history summaries. Failed
requests can be retried without recording false attempts.

Configuration, implementation details, validation results and the remaining
incomplete-answer grading limitation (Aniketh Kancherla):
[QWEN_INTEGRATION.md](docs/QWEN_INTEGRATION.md).
