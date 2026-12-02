"""Contextual mode on answer plans, with TransformConfig(answer_plan=PlanConfig()) (ADR 0007, 0008)."""

import json

import pytest
from verbatim_core import (
    Chunk,
    ConfigurationError,
    ExtractedSpan,
    Extraction,
    TransformConfig,
    Transformer,
    UpstreamError,
)
from verbatim_core.extractors import SpanExtractor
from verbatim_core.llm_client import Completion
from verbatim_core.plan import LLMPlan, PlanConfig, PlanText, QuoteItem
from verbatim_core.templates import TemplateManager
from verbatim_core.templates.contextual import ContextualTemplate

CHUNKS = [
    Chunk(id="monograph", text="Dose: 20 mg once daily.\n\nCrCl 15-49 ml/min: 15 mg once daily."),
    Chunk(id="textbook", text="Contraindicated below 15 ml/min. Take with food."),
    Chunk(id="guideline", text="Dose: 20 mg once daily."),
]
GERMAN = PlanText(
    fallback_intro="Die Quellen enthalten dazu folgende Aussagen:",
    references_label="Weitere Belege:",
    no_evidence="Keine Belegstelle gefunden.",
)


class SentenceExtractor(SpanExtractor):
    """Extracts every paragraph or sentence of every chunk."""

    def extract(self, question, chunks, *, config=None):
        spans = []
        for chunk in chunks:
            start = 0
            for part in chunk.text.replace(". ", ".|").replace("\n\n", "|").split("|"):
                begin = chunk.text.index(part, start)
                spans.append(
                    ExtractedSpan(
                        chunk_id=chunk.id, start=begin, end=begin + len(part), text=part, score=1.0
                    )
                )
                start = begin + len(part)
        return Extraction(spans=spans)


class PlanLLM:
    """Replies with a fixed plan or template, and records how it was asked."""

    model = "fake-llm"
    temperature = 0.0

    def __init__(self, reply="", template="", error=None):
        self.reply = reply
        self.template = template
        self.error = error
        self.calls = []

    def completion(self, prompt, **settings):
        self.calls.append({"prompt": prompt, **settings})
        if self.error:
            raise self.error
        return Completion(text=self.reply, model="fake-llm-1", input_tokens=10, output_tokens=5)

    async def completion_async(self, prompt, **settings):
        return self.completion(prompt, **settings)

    def template_completion(self, question, spans, citation_count, **settings):
        self.calls.append({"spans": spans, **settings})
        return Completion(text=self.template)

    async def template_completion_async(self, *args, **settings):
        return self.template_completion(*args, **settings)


def transformer(llm, plan=None, **strategy_settings):
    templates = TemplateManager(llm_client=llm, default_mode="contextual")
    strategy_settings.setdefault("plan_text", GERMAN)
    templates.strategies["contextual"] = ContextualTemplate(llm, **strategy_settings)
    config = TransformConfig(
        template_mode="contextual", answer_plan=plan or PlanConfig(max_items=3)
    )
    return Transformer(SentenceExtractor(), templates, config=config)


def plan_reply(**plan):
    return json.dumps({"intro": None, "sections": [], **plan})


class TestLLMPlan:
    REPLY = plan_reply(
        intro="Zur Dosierung von Rivaroxaban:",
        sections=[
            {"label": "Dosierung", "items": [{"spans": [2, 99]}, {"spans": [1]}]},
            {"label": "Kontraindikation", "items": [{"spans": [3, 1]}]},
        ],
    )

    def test_the_llm_sees_every_candidate_in_full_and_gets_the_plan_schema(self):
        llm = PlanLLM(self.REPLY)

        transformer(llm).transform("Dosis?", CHUNKS)

        [call] = llm.calls
        assert call["json_schema"] == {"name": "answer_plan", "schema": LLMPlan.model_json_schema()}
        assert "[1] Dose: 20 mg once daily." in call["prompt"]
        assert "[2] Contraindicated below 15 ml/min." in call["prompt"]
        assert "[3] CrCl 15-49 ml/min: 15 mg once daily." in call["prompt"]
        assert "at most 3 items" in call["prompt"]

    def test_the_answer_is_the_validated_plan_rendered_with_citations_in_order(self):
        answer = transformer(PlanLLM(self.REPLY)).transform("Dosis?", CHUNKS)

        assert answer.text == (
            "Zur Dosierung von Rivaroxaban:\n\n"
            "**Dosierung**\n- [1] Contraindicated below 15 ml/min.\n- [2] Dose: 20 mg once daily.\n\n"
            "**Kontraindikation**\n- [3] CrCl 15-49 ml/min: 15 mg once daily."
        )
        assert [(c.number, c.type, c.chunk_id) for c in answer.citations] == [
            (1, "display", "textbook"),
            (2, "display", "monograph"),
            (3, "display", "monograph"),
            (4, "reference", "textbook"),
            (5, "reference", "guideline"),
        ]
        assert answer.usage[-1].units["llm_calls"] == 1

    def test_the_answer_plan_numbers_spans_by_their_place_in_the_answer_spans(self):
        answer = transformer(PlanLLM(self.REPLY)).transform("Dosis?", CHUNKS)

        dose, contraindication = answer.plan.sections[0].items
        assert (dose, contraindication) == (QuoteItem(spans=[3]), QuoteItem(spans=[1]))
        assert answer.spans[3 - 1].text == "Contraindicated below 15 ml/min."
        assert answer.spans[1 - 1].text == "Dose: 20 mg once daily."
        [crcl] = answer.plan.sections[1].items
        assert answer.spans[crcl.spans[0] - 1].text == "CrCl 15-49 ml/min: 15 mg once daily."

    def test_hidden_citations_leave_no_markers_and_keep_the_citations(self):
        llm = PlanLLM(self.REPLY)
        templates = TemplateManager(llm_client=llm, default_mode="contextual")
        config = TransformConfig(
            template_mode="contextual", citation_mode="hidden", answer_plan=PlanConfig()
        )

        answer = Transformer(SentenceExtractor(), templates, config=config).transform(
            "Dosis?", CHUNKS
        )

        assert "[" not in answer.text
        assert [c.type for c in answer.citations][:3] == ["display"] * 3

    @pytest.mark.parametrize(
        "reply", ["not json", plan_reply(sections=[{"label": None, "items": [{"spans": [42]}]}])]
    )
    def test_an_unusable_plan_falls_back_to_the_first_candidates(self, reply):
        answer = transformer(PlanLLM(reply)).transform("Dosis?", CHUNKS)

        assert answer.text.startswith(
            "Die Quellen enthalten dazu folgende Aussagen:\n\n- [1] Dose: 20 mg once daily."
        )
        assert [warning.code for warning in answer.warnings] == ["template_fallback"]

    def test_a_failed_call_falls_back_and_a_rejected_key_propagates(self):
        failed = UpstreamError("The LLM service failed.", code="server_error", service="llm")
        answer = transformer(PlanLLM(error=failed)).transform("Dosis?", CHUNKS)
        assert [warning.code for warning in answer.warnings] == ["template_fallback"]

        rejected = ConfigurationError(
            "The LLM service rejected the key.", code="authentication_failed"
        )
        with pytest.raises(ConfigurationError):
            transformer(PlanLLM(error=rejected)).transform("Dosis?", CHUNKS)

    async def test_the_async_path_writes_the_same_answer(self):
        sync = transformer(PlanLLM(self.REPLY)).transform("Dosis?", CHUNKS)
        events = [
            event async for event in transformer(PlanLLM(self.REPLY)).astream("Dosis?", CHUNKS)
        ]

        assert [event.type for event in events] == ["spans", "answer"]
        assert events[-1].answer == sync

    def test_unused_spans_are_listed_when_the_config_asks(self):
        llm = PlanLLM(plan_reply(sections=[{"label": None, "items": [{"spans": [1]}]}]))

        answer = transformer(llm, PlanConfig(show_references=True)).transform("Dosis?", CHUNKS)

        assert answer.text == "- [1] Dose: 20 mg once daily.\n\nWeitere Belege: [2] [3] [4] [5]"


class TestCompatibility:
    def test_without_the_switch_contextual_answers_are_as_before(self):
        llm = PlanLLM(template="Antwort: [SPAN_1]")
        templates = TemplateManager(llm_client=llm, default_mode="contextual")
        config = TransformConfig(template_mode="contextual")

        answer = Transformer(SentenceExtractor(), templates, config=config).transform(
            "Dosis?", CHUNKS
        )

        assert answer.text == "Antwort: [1] Dose: 20 mg once daily."
        assert answer.plan is None
        assert "plan" not in answer.model_dump()

    def test_the_switch_leaves_other_modes_alone(self):
        config = TransformConfig(template_mode="static", answer_plan=PlanConfig())
        answer = Transformer(SentenceExtractor(), TemplateManager(), config=config).transform(
            "Dosis?", CHUNKS
        )
        before = Transformer(SentenceExtractor(), TemplateManager()).transform("Dosis?", CHUNKS)

        assert answer == before

    def test_an_answer_with_a_plan_serialises_it(self):
        answer = transformer(PlanLLM(TestLLMPlan.REPLY)).transform("Dosis?", CHUNKS)

        assert answer.model_dump()["plan"]["sections"][0]["label"] == "Dosierung"


class TestPlanPrompt:
    REPLY = plan_reply(sections=[{"label": None, "items": [{"spans": [1, 2, 3, 4]}]}])

    def test_supporting_spans_are_capped_by_the_config(self):
        answer = transformer(PlanLLM(self.REPLY)).transform("Dosis?", CHUNKS)

        assert answer.text == "- [1] Dose: 20 mg once daily. [2] [3]"
        assert answer.plan.sections[0].items == [QuoteItem(spans=[1, 3, 2])]
        assert len(answer.citations) == 5

    def test_a_custom_plan_prompt_is_used_with_the_plan_variables(self):
        llm = PlanLLM(self.REPLY)
        prompt = "Frage: {{ question }}\n{{ candidates_block }}\nmax {{ max_items }}/{{ max_support }} {{ answer_language }}"

        german = GERMAN.model_copy(update={"language": "Deutsch"})
        transformer(llm, plan_prompt=prompt, plan_text=german).transform("Dosis?", CHUNKS)

        assert llm.calls[0]["prompt"].startswith("Frage: Dosis?\n[1] Dose: 20 mg once daily.")
        assert llm.calls[0]["prompt"].endswith("max 3/2 Deutsch")
        assert llm.calls[0]["json_schema"]["name"] == "answer_plan"

    def test_a_template_prompt_is_not_used_for_plans(self):
        llm = PlanLLM(self.REPLY, template="[SPAN_2]")

        transformer(llm, template_prompt="{{ spans_block }}").transform("Dosis?", CHUNKS)

        [call] = llm.calls
        assert "json_schema" in call

    def test_an_unknown_variable_in_a_plan_prompt_raises_at_once(self):
        with pytest.raises(ConfigurationError) as raised:
            ContextualTemplate(PlanLLM(), plan_prompt="{{ quotes }}")

        assert raised.value.code == "invalid_value"
        assert "candidates_block" in str(raised.value)

    @pytest.mark.parametrize(
        ("language", "expected"),
        [("German", "in German."), (None, "in the language of the quotes.")],
    )
    def test_the_bundled_prompt_asks_for_the_answer_language(self, language, expected):
        llm = PlanLLM(self.REPLY)

        transformer(llm, plan_text=PlanText(language=language)).transform("Dosage?", CHUNKS)

        assert f"Write the intro and the labels {expected}" in llm.calls[0]["prompt"]
        assert "complete sentence that introduces the quotes" in llm.calls[0]["prompt"]
        assert "at most 2 supporting quotes per item" in llm.calls[0]["prompt"]


def test_the_calls_plan_text_sets_the_language_and_the_fallback_of_an_llm_plan():
    """PlanConfig(text=...) wins over the strategy's plan_text, in the prompt and in the fallback."""
    german = GERMAN.model_copy(update={"language": "German"})
    llm = PlanLLM("not a plan")

    answer = transformer(llm, PlanConfig(max_items=3, text=german), plan_text=PlanText()).transform(
        "Dosis?", CHUNKS
    )

    assert "and the labels in German." in llm.calls[0]["prompt"]
    assert answer.text.startswith("Die Quellen enthalten dazu folgende Aussagen:")


def test_an_unknown_default_mode_warns_and_stays_static():
    with pytest.warns(UserWarning, match="Unknown template mode 'contextal'"):
        templates = TemplateManager(default_mode="contextal")
    assert templates.config.template_mode == "static"
