"""Small CPU fine-tuning experiments reusing the hand-written CS336 model."""

import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "assignment1-basics"))

SPECIAL = "<|endoftext|>"
PROMPT_FORMAT = "short_qa_v1"


def question_prompt(question):
    return f"User: {question.strip()}\nAssistant:"
