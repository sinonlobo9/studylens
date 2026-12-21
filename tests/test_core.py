import pytest
from pydantic import ValidationError

from studylens.rag.retrieve import rrf
from studylens.safety import safety_filter
from studylens.schemas import Quiz, QuizQuestion

MCQ = {
    "type": "mcq",
    "question": "Where is the Calvin cycle?",
    "options": ["stroma", "thylakoid", "matrix", "cytoplasm"],
    "answer": "stroma",
    "citations": ["biology_energy.md#2"],
}


def test_valid_quiz():
    assert Quiz(title="t", questions=[MCQ]).questions[0].answer == "stroma"


@pytest.mark.parametrize(
    "bad", [{"answer": "nucleus"}, {"options": ["a", "b", "c"]}, {"options": ["a", "a", "b", "c"], "answer": "a"}]
)
def test_invalid_mcq_rejected(bad):
    with pytest.raises(ValidationError):
        QuizQuestion(**(MCQ | bad))


def test_short_answer_needs_no_options():
    assert QuizQuestion(type="short", question="Define photolysis.", answer="splitting water").options == []


@pytest.mark.parametrize(
    "text,ok",
    [
        ("What is RuBisCO?", True),
        ("my card is 4111 1111 1111 1111", False),
        ("ssn 123-45-6789", False),
        ("email me at a.b@example.com", False),
        ("", False),
        ("x" * 5000, False),
    ],
)
def test_safety(text, ok):
    assert safety_filter(text)[0] is ok


def test_rrf_rewards_agreement():
    scores = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62) and scores["a"] == scores["b"]
    assert scores["a"] > scores["c"] > 0 and scores["d"] == pytest.approx(1 / 63)
