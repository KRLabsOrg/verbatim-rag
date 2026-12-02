"""Composers and AnswerOptions: one pipeline from spans to answer (ADR 0011)."""

import asyncio
import json

import pytest
from verbatim_core import (
    AnswerOptions,
    AnswerPlan,
    AnswerText,
    Chunk,
    ConfigurationError,
    ExtractedSpan,
    Extraction,
    FieldItem,
    Fields,
    Fixed,
    InvalidInputError,
    LLMPlan,
    LLMTemplate,
    PlanSection,
    TransformConfig,
    Transformer,
)
from verbatim_core.extractors import SpanExtractor
from verbatim_core.llm_client import Completion
from verbatim_core.plan import PlanConfig
from verbatim_core.templates import TemplateManager
from verbatim_core.templates.contextual import ContextualTemplate

CHUNKS = [
    Chunk(id="monograph", text="Dose: 20 mg once daily.\n\nCrCl 15-49 ml/min: 15 mg once daily."),
    Chunk(id="textbook", text="Contraindicated below 15 ml/min. Take with food."),
]
GERMAN = AnswerText(
    language="German",
    fallback_intro="Die Quellen enthalten dazu folgende Aussagen:",
    references_label="Weitere Belege:",
    no_evidence="Keine Belegstelle gefunden.",
)


class SentenceExtractor(SpanExtractor):
    """Extracts every paragraph or sentence of every chunk; a field gets the sentences with its name."""

    def extract(self, question, chunks, *, config=None):
        spans = []
        for chunk in chunks:
            start = 0
            for part in chunk.text.replace(". ", ".|").replace("\n\n", "|").split("|"):
                begin = chunk.text.index(part, start)
                if question.lower() in part.lower() or question == "*":
                    spans.append(
                        ExtractedSpan(
                            chunk_id=chunk.id,
                            start=begin,
                            end=begin + len(part),
                            text=part,
                            score=1.0,
                        )
                    )
                start = begin + len(part)
        return Extraction(spans=spans)


class FakeLLM:
    """Replies with a fixed plan or template."""

    model = "fake-llm"
    temperature = 0.0

    def __init__(self, reply="", template=""):
        self.reply = reply
        self.template = template
        self.prompts = []

    def completion(self, prompt, **settings):
        self.prompts.append(prompt)
        return Completion(text=self.reply)

    async def completion_async(self, prompt, **settings):
        return self.completion(prompt, **settings)

    def template_completion(self, question, spans, citation_count, **settings):
        return Completion(text=self.template)

    async def template_completion_async(self, *args, **settings):
        return self.template_completion(*args, **settings)


PLAN = json.dumps(
    {
        "intro": "Zur Dosierung:",
        "sections": [{"label": "Dosierung", "items": [{"spans": [2]}, {"spans": [1]}]}],
    }
)


def test_fixed_without_a_template_shows_the_intro_and_the_quotes():
    answer = Transformer(SentenceExtractor(), options=AnswerOptions(text=GERMAN)).transform(
        "*", CHUNKS
    )

    assert answer.text.startswith("Die Quellen enthalten dazu folgende Aussagen:\n\n")
    assert "[1] Dose: 20 mg once daily." in answer.text


def test_fixed_fills_a_template_with_the_options_citation_format():
    composer = Fixed("Dosis: [SPAN_1]")
    options = AnswerOptions(citation_format="<{number}>")

    answer = Transformer(SentenceExtractor(), composer=composer, options=options).transform(
        "dose", CHUNKS
    )

    assert answer.text == "Dosis: <1> Dose: 20 mg once daily."


def test_fixed_any_of_gives_a_question_the_same_template_every_time():
    composer = Fixed.any_of(["A: [DISPLAY_SPANS]", "B: [DISPLAY_SPANS]"])
    transformer = Transformer(SentenceExtractor(), composer=composer)

    texts = {transformer.transform("dose", CHUNKS).text for _ in range(3)}

    assert len(texts) == 1


def test_fields_are_filled_by_the_extractor_in_the_options_language():
    plan = AnswerPlan(
        sections=[
            PlanSection(
                items=[
                    FieldItem(name="Dosis", question="dose"),
                    FieldItem(name="Schwangerschaft", question="pregnancy", required=True),
                ]
            )
        ]
    )

    answer = Transformer(
        SentenceExtractor(), composer=Fields(plan), options=AnswerOptions(text=GERMAN)
    ).transform("Rivaroxaban", CHUNKS)

    assert (
        answer.text
        == "- **Dosis:** [1] Dose: 20 mg once daily.\n- **Schwangerschaft:** Keine Belegstelle gefunden."
    )
    assert [span.text for span in answer.field_spans()["Dosis"]] == ["Dose: 20 mg once daily."]


def test_llm_plan_answers_as_the_older_contextual_plan_did():
    """The same plan settings through the composer and through the templates give the same answer."""
    composer_answer = Transformer(
        SentenceExtractor(),
        composer=LLMPlan(FakeLLM(PLAN)),
        options=AnswerOptions(text=GERMAN, max_quotes=3, citation_format="[cite{number}]"),
    ).transform("*", CHUNKS)

    llm = FakeLLM(PLAN)
    templates = TemplateManager(llm_client=llm, default_mode="contextual")
    templates.strategies["contextual"] = ContextualTemplate(
        llm, plan_text=GERMAN, citation_format="[cite{number}]"
    )
    config = TransformConfig(
        template_mode="contextual", answer_plan=PlanConfig(max_items=3, text=GERMAN)
    )
    older_answer = Transformer(SentenceExtractor(), templates, config=config).transform("*", CHUNKS)

    assert composer_answer == older_answer
    assert composer_answer.text.startswith(
        "Zur Dosierung:\n\n**Dosierung**\n- [cite1] Contraindicated"
    )


def test_llm_plan_asks_for_the_options_language_and_may_write_leads():
    reply = json.dumps(
        {
            "intro": None,
            "sections": [
                {"label": None, "items": [{"lead": "Zur Kontraindikation:", "spans": [2]}]}
            ],
        }
    )
    llm = FakeLLM(reply)

    answer = Transformer(
        SentenceExtractor(), composer=LLMPlan(llm, leads=True), options=AnswerOptions(text=GERMAN)
    ).transform("*", CHUNKS)

    assert "the leads and the labels in German" in llm.prompts[0]
    assert answer.text == "Zur Kontraindikation: [1] Contraindicated below 15 ml/min."


def test_llm_template_fills_the_llms_text_and_cites_the_rest_with_the_options_label():
    llm = FakeLLM(template="Die Dosis: [SPAN_1]")

    answer = Transformer(
        SentenceExtractor(),
        composer=LLMTemplate(llm),
        options=AnswerOptions(text=GERMAN, max_quotes=1),
    ).transform("*", CHUNKS)

    assert answer.text.startswith("Die Dosis: [1] Dose: 20 mg once daily.\n\nWeitere Belege: [2]")


def test_a_call_can_change_the_composer_and_the_options():
    transformer = Transformer(SentenceExtractor(), composer=Fixed("A: [SPAN_1]"))

    answer = asyncio.run(
        transformer.atransform(
            "dose",
            CHUNKS,
            composer=Fixed("B: [SPAN_1]"),
            options=AnswerOptions(citation_mode="hidden"),
        )
    )

    assert answer.text == "B: Dose: 20 mg once daily."


def test_the_two_forms_are_not_mixed():
    with pytest.raises(ConfigurationError):
        Transformer(SentenceExtractor(), TemplateManager(), composer=Fixed())
    with pytest.raises(ConfigurationError):
        Transformer(SentenceExtractor(), config=TransformConfig())
    with pytest.raises(InvalidInputError):
        Transformer(SentenceExtractor(), composer=Fixed()).transform(
            "*", CHUNKS, config=TransformConfig()
        )


def test_a_bad_citation_format_is_refused():
    with pytest.raises(ValueError, match="citation_format"):
        AnswerOptions(citation_format="{page}")
