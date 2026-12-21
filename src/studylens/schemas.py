"""Validated output formats for quizzes and flashcards (v1 parsed free-form JSON and fell back to raw text)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class QuizQuestion(BaseModel):
    type: Literal["mcq", "short"]
    question: str = Field(min_length=5)
    options: list[str] = Field(default_factory=list)
    answer: str
    explanation: str = ""
    citations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_mcq(self) -> QuizQuestion:
        if self.type == "mcq":
            if len(self.options) != 4 or len(set(self.options)) != 4:
                raise ValueError("an mcq needs exactly 4 distinct options")
            if self.answer not in self.options:
                raise ValueError("the mcq answer must be one of the options")
        return self


class Quiz(BaseModel):
    title: str
    questions: list[QuizQuestion] = Field(min_length=1)


class Flashcard(BaseModel):
    front: str = Field(min_length=2)
    back: str = Field(min_length=2)
    citations: list[str] = Field(default_factory=list)


class FlashcardDeck(BaseModel):
    title: str
    cards: list[Flashcard] = Field(min_length=1)
