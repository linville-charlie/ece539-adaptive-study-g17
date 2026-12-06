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
# - Quentin Schultz
# - Aniketh Kancherla
# - Charlie Linville
#
# This file header was last modified 6 Dec 2026.
"""Adaptive Study.

A project for UW-Madison's CS 539 _Intro to Artificial Neural Networks_ class.

This is a Neural Network-powered study assistant that tries to guess which facts
you're most likely to get wrong to help you learn them more effectively.
"""

from ece539_adaptive_study_g17.questions.qwen_generator import (
    OllamaDidNotStartError,
    OllamaNotInstalledError,
    QwenNotInstalledError,
)


def main() -> None:  # noqa: PLR0915 -- Keep startup and cleanup in one place.
    """Run the program."""
    # ruff: noqa: PLC0415 -- Keep offline dataset commands independent of the GUI.
    # Import the desktop application only when launching it. Dataset tools are headless.
    import os
    from pathlib import Path

    import platformdirs
    from sqlalchemy import create_engine

    from ece539_adaptive_study_g17.database.database_controller import (
        DatabaseController,
    )
    from ece539_adaptive_study_g17.questions.concept_selector import ConceptSelector
    from ece539_adaptive_study_g17.questions.question_controller import (
        QuestionController,
    )
    from ece539_adaptive_study_g17.questions.qwen_generator import (
        CLOUD_HOST,
        QwenQuestionGenerator,
    )
    from ece539_adaptive_study_g17.ui.ui_app import UIApp

    db_file = (
        platformdirs.user_data_path("Adaptive Study", "ECE/CS/MS 359 Group 17")
        / "adaptive_study_data.db"
    )
    if not db_file.exists():
        db_file.parent.mkdir(parents=True, exist_ok=True)

    # Prefer an explicitly configured model, then the user's local checkpoint.
    # A source checkout includes Charlie's existing seven-input checkpoint.
    configured_model = os.getenv("ECE539_MODEL_PATH")
    concept_selector_file = db_file.parent.joinpath("local_selector.pth")
    if configured_model:
        concept_selector_file = Path(configured_model).expanduser()
    elif not concept_selector_file.exists():
        concept_selector_file = (
            Path(__file__)
            .resolve()
            .parents[2]
            .joinpath("models", "lstm-ednet-5000-5epochs.pt")
        )

    engine = create_engine("sqlite:///" + str(db_file))
    database_controller = DatabaseController(engine)
    try:
        concept_selector = ConceptSelector(concept_selector_file, database_controller)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"Unable to load the concept model: {error}")
        print(
            "Set ECE539_MODEL_PATH to a compatible "
            "seven-input mixed-history checkpoint."
        )
        engine.dispose()
        return

    cloud_model = os.getenv("OLLAMA_CLOUD_MODEL")
    if cloud_model:
        language_model = QwenQuestionGenerator(
            host=CLOUD_HOST,
            model=cloud_model,
            api_key=os.getenv("OLLAMA_API_KEY"),
        )
    else:
        language_model = QwenQuestionGenerator(model="ministral-3:latest")
    try:
        try:
            language_model.start()
        except OllamaNotInstalledError:
            print("Please install Ollama before starting Adaptive Study.")
            return
        except OllamaDidNotStartError:
            print("Ollama did not start. Check the local server and try again.")
            return
        except QwenNotInstalledError as error:
            print(f"Qwen not found. Please run `ollama pull {error.model}`.")
            print("Available models:\n", *(f"- {model}\n" for model in error.available))
            return
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Unable to start the language model: {error}")
            return
        question_controller = QuestionController(
            database_controller, concept_selector, language_model=language_model
        )
        ui_app = UIApp(
            question_controller=question_controller,
            database_controller=database_controller,
        )
        ui_app.run()
    finally:
        language_model.stop()
        engine.dispose()


if __name__ == "__main__":
    main()
