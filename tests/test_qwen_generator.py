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
#
# This file header was last modified 21 Nov 2026.
"""Check short-answer generation and grading with simulated model replies."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from typing import cast
from urllib.request import Request

import pytest

from ece539_adaptive_study_g17.database.concept import Concept
from ece539_adaptive_study_g17.database.fact import Fact
from ece539_adaptive_study_g17.questions import qwen_generator
from ece539_adaptive_study_g17.questions.answer import ShortAnswerAnswer
from ece539_adaptive_study_g17.questions.question import (
    Question,
    QuestionType,
    ShortAnswerQuestion,
)
from ece539_adaptive_study_g17.questions.qwen_generator import (
    CLOUD_HOST,
    QwenQuestionGenerator,
)


def question(
    kind: QuestionType | None = None,
    correct_answer: str = "photosynthesis",
    context: str = (
        "Plants convert light energy to chemical energy during photosynthesis."
    ),
) -> Question:
    if kind is None:
        kind = ShortAnswerQuestion()
    concept = cast(Concept, SimpleNamespace(field=SimpleNamespace(name="Biology")))
    context_fact = cast(
        Fact,
        SimpleNamespace(
            value_str=context,
            field_column=SimpleNamespace(name="description"),
        ),
    )
    answer_fact = cast(
        Fact,
        SimpleNamespace(
            value_str=correct_answer,
            field_column=SimpleNamespace(name="process"),
        ),
    )
    return Question(concept, [context_fact], answer_fact, kind)


def answer(response: str) -> ShortAnswerAnswer:
    return ShortAnswerAnswer(question(), response)


def test_question_uses_facts_and_rejects_answer_leak() -> None:
    generator = QwenQuestionGenerator()
    outputs = iter(
        [
            "Is photosynthesis the answer?",
            "What process converts light energy to chemical energy in plants?",
        ]
    )
    prompts = []

    def complete(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    generator._complete = complete
    assert generator.get_question_text(question()) == (
        "What process converts light energy to chemical energy in plants?"
    )
    assert '"value": "photosynthesis"' in prompts[0]
    assert '"column": "process"' in prompts[0]
    assert "short-answer" in prompts[0]
    expected_attempts = 2
    assert len(prompts) == expected_attempts


def test_short_answer_can_be_a_single_letter() -> None:
    generator = QwenQuestionGenerator()
    generator._complete = lambda prompt: "What grade does the top tier receive?"
    data = question(correct_answer="A", context="The top tier receives grade A.")
    assert generator.get_question_text(data) == "What grade does the top tier receive?"


def test_rejects_other_question_types() -> None:
    generator = QwenQuestionGenerator()
    with pytest.raises(ValueError, match="type"):
        generator.get_question_text(question(QuestionType()))
    with pytest.raises(TypeError, match="question"):
        ShortAnswerAnswer(question(QuestionType()), "photosynthesis")


def test_grades_equivalent_answer() -> None:
    generator = QwenQuestionGenerator()
    prompts = []

    def complete(prompt: str) -> str:
        prompts.append(prompt)
        return "CORRECT"

    generator._complete = complete
    result = generator.evaluate_question_answer(
        answer("converting sunlight into chemical energy in plants")
    )
    assert result.is_correct
    assert result.correct_answer == "photosynthesis"
    assert '"learner_answer": "converting sunlight' in prompts[0]
    assert '"value": "photosynthesis"' in prompts[0]


def test_grades_wrong_and_empty_answers() -> None:
    generator = QwenQuestionGenerator()
    generator._complete = lambda prompt: "INCORRECT"
    result = generator.evaluate_question_answer(answer("cellular respiration"))
    assert not result.is_correct
    assert result.correct_answer == "photosynthesis"

    generator._complete = lambda prompt: pytest.fail("Empty answer sent to model")
    assert not generator.evaluate_question_answer(answer("  ")).is_correct


def test_exact_answer_does_not_need_model() -> None:
    generator = QwenQuestionGenerator()
    generator._complete = lambda prompt: pytest.fail("Exact answer sent to model")
    assert generator.evaluate_question_answer(answer(" PHOTOSYNTHESIS ")).is_correct


def test_rejects_unclear_grading_reply() -> None:
    generator = QwenQuestionGenerator()
    generator._complete = lambda prompt: "Maybe"
    with pytest.raises(ValueError, match="grading"):
        generator.evaluate_question_answer(answer("photosyn"))


def test_chat_request_uses_local_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Request, timeout: int) -> io.BytesIO:
        assert request.full_url == "http://127.0.0.1:11434/v1/chat/completions"
        assert isinstance(request.data, bytes)
        assert json.loads(request.data)["model"] == "qwen3:8b-q4_K_M"
        expected_timeout = 90
        assert timeout == expected_timeout
        return io.BytesIO(
            json.dumps(
                {"choices": [{"message": {"content": "What process is this?"}}]}
            ).encode()
        )

    monkeypatch.setattr(qwen_generator, "urlopen", fake_urlopen)
    assert QwenQuestionGenerator()._complete("test") == "What process is this?"


def test_chat_request_uses_ollama_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    generator = QwenQuestionGenerator(
        host=CLOUD_HOST, model="kimi-k2.6:cloud", api_key="test-key"
    )

    def fake_urlopen(request: Request, timeout: int) -> io.BytesIO:
        assert request.full_url == "https://ollama.com/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer test-key"
        assert isinstance(request.data, bytes)
        payload = json.loads(request.data)
        assert payload["model"] == "kimi-k2.6"
        assert payload["reasoning_effort"] == "none"
        return io.BytesIO(b'{"choices": [{"message": {"content": "Question?"}}]}')

    monkeypatch.setattr(qwen_generator, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        qwen_generator.subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail("Started a local Ollama server"),
    )
    generator.start()
    assert generator._complete("test") == "Question?"
    generator.stop()


def test_cloud_prompt_does_not_use_qwen_instruction() -> None:
    generator = QwenQuestionGenerator(
        host=CLOUD_HOST, model="kimi-k2.6:cloud", api_key="test-key"
    )
    prompts = []

    def complete(prompt: str) -> str:
        prompts.append(prompt)
        return "What process converts light energy to chemical energy in plants?"

    generator._complete = complete
    generator.get_question_text(question())
    assert not prompts[0].startswith("/no_think")


def test_ollama_cloud_requires_api_key() -> None:
    generator = QwenQuestionGenerator(host=CLOUD_HOST, model="cloud-model")
    with pytest.raises(RuntimeError, match="OLLAMA_API_KEY"):
        generator.start()


def test_reuses_existing_ollama_server(monkeypatch: pytest.MonkeyPatch) -> None:
    generator = QwenQuestionGenerator()
    monkeypatch.setattr(generator, "_server_ready", lambda: True)
    monkeypatch.setattr(
        qwen_generator.subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail("Started another Ollama server"),
    )
    monkeypatch.setattr(
        qwen_generator,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(
            b'{"models": [{"name": "qwen3:8b-q4_K_M"}]}'
        ),
    )
    generator.start()
    generator.stop()


def test_stops_ollama_server_it_started(monkeypatch: pytest.MonkeyPatch) -> None:
    generator = QwenQuestionGenerator()
    ready = iter([False, True, True])
    stopped = []
    server = SimpleNamespace(
        poll=lambda: None,
        terminate=lambda: stopped.append(True),
        wait=lambda timeout=None: 0,
    )
    monkeypatch.setattr(generator, "_server_ready", lambda: next(ready))
    monkeypatch.setattr(qwen_generator.shutil, "which", lambda name: "/usr/bin/ollama")
    monkeypatch.setattr(
        qwen_generator.subprocess, "Popen", lambda *args, **kwargs: server
    )
    monkeypatch.setattr(
        qwen_generator,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(
            b'{"models": [{"name": "qwen3:8b-q4_K_M"}]}'
        ),
    )
    generator.start()
    generator.stop()
    assert stopped == [True]


def test_missing_model_stops_new_server(monkeypatch: pytest.MonkeyPatch) -> None:
    generator = QwenQuestionGenerator()
    ready = iter([False, True, True])
    stopped = []
    server = SimpleNamespace(
        poll=lambda: None,
        terminate=lambda: stopped.append(True),
        wait=lambda timeout=None: 0,
    )
    monkeypatch.setattr(generator, "_server_ready", lambda: next(ready))
    monkeypatch.setattr(qwen_generator.shutil, "which", lambda name: "/usr/bin/ollama")
    monkeypatch.setattr(
        qwen_generator.subprocess, "Popen", lambda *args, **kwargs: server
    )
    monkeypatch.setattr(
        qwen_generator,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(b'{"models": []}'),
    )
    with pytest.raises(RuntimeError, match="ollama pull qwen3:8b-q4_K_M"):
        generator.start()
    assert stopped == [True]
