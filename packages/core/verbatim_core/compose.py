"""Composers: who shapes an answer from its spans, and how freely (ADR 0011).

Every answer goes the same way: the extractor finds spans, a composer lays out the answer, and
one renderer writes the span text and the citation markers. The composers, from strict to free:

- `Fixed`: the developer's placeholder template, or one chosen from several by the question
- `Fields`: the developer's plan; the extractor fills its field items
- `LLMPlan`: the LLM chooses, orders and labels the quotes as a plan the library validates;
  with ``leads=True`` it also writes a sentence before each quote
- `LLMTemplate`: the LLM writes free text with ``[SPAN_n]`` placeholders

`AnswerOptions` holds the settings every composer shares: the fixed texts and language, the
citation markers and the limits.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, field_validator
from typing_extensions import override

from verbatim_core._transform_config import TransformConfig, check_citation_format
from verbatim_core.plan import AnswerPlan, AnswerText, PlanConfig
from verbatim_core.templates.contextual import ContextualTemplate
from verbatim_core.templates.question_specific import QuestionSpecificTemplate
from verbatim_core.templates.random import RandomTemplate
from verbatim_core.templates.static import StaticTemplate

if TYPE_CHECKING:
    from collections.abc import Sequence

    from verbatim_core.llm_client import LLMClient
    from verbatim_core.templates.base import TemplateStrategy

__all__ = ["AnswerOptions", "Composer", "Fields", "Fixed", "LLMPlan", "LLMTemplate"]


class AnswerOptions(BaseModel):
    """The settings of an answer that every composer shares."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    # The language and the fixed texts of the answer
    text: AnswerText = Field(default_factory=AnswerText)
    citation_mode: Literal["inline", "hidden"] = "inline"  # citation markers in the text, or none
    citation_format: str = "[{number}]"  # the marker, with {number} and {span_id}
    # The quotes the answer shows; the other spans are cited for reference only
    max_quotes: PositiveInt = 6
    # The spans an LLM plan chooses from, without repeats, chunks taking turns
    max_candidates: PositiveInt = 20
    # Further sources an LLM plan may cite next to a quote
    max_support: NonNegativeInt = 2
    # Quotes in a plan without the line breaks and indentation of their source page.
    # Placeholder templates keep the source's layout.
    compact_quotes: bool = True
    # After the answer, the cited spans it doesn't show, under text.references_label (plans)
    show_references: bool = False

    @field_validator("citation_format")
    @classmethod
    def _valid_citation_format(cls, citation_format: str) -> str:
        return check_citation_format(citation_format)


class Composer(ABC):
    """Lays out the answer of a call: who shapes it, and how freely."""

    @abstractmethod
    def _call(self, options: AnswerOptions) -> tuple[TransformConfig, TemplateStrategy]:
        """Return the config and the template strategy the Transformer answers a call with."""

    def _plan_config(self, options: AnswerOptions, **settings: Any) -> PlanConfig:  # noqa: ANN401
        return PlanConfig(
            max_candidates=options.max_candidates,
            max_items=options.max_quotes,
            max_support=options.max_support,
            compact_quotes=options.compact_quotes,
            show_references=options.show_references,
            text=options.text,
            **settings,
        )


def _config(options: AnswerOptions, **settings: Any) -> TransformConfig:  # noqa: ANN401
    """Return the call config of the options; the citation settings are always the call's own."""
    return TransformConfig(
        citation_mode=options.citation_mode,
        citation_format=options.citation_format,
        max_display_spans=options.max_quotes,
        drop_repeated_spans=True,
        **settings,
    )


class Fixed(Composer):
    """The developer's placeholder template. No LLM writes the answer.

    A template has ``[DISPLAY_SPANS]`` (the shown quotes, one after another), ``[SPAN_n]`` (quote
    n) and ``[CITATION_REFS]`` (the markers of the spans cited for reference only). Without a
    template, the answer is the intro of `AnswerText`, then the quotes.
    """

    def __init__(self, template: str | None = None) -> None:
        """Answer every question with one template.

        :param template: The template; None for the intro of `AnswerOptions.text`, then the quotes
        """
        self._template = template
        self._strategy: TemplateStrategy | None = None
        self._mode: Literal["static", "random", "question_specific"] = "static"
        self._seed: int | None = None

    @classmethod
    def any_of(cls, templates: Sequence[str], *, seed: int | None = None) -> Fixed:
        """Choose one of several templates by the question: the same question, the same template.

        :param templates: The templates to choose from
        :param seed: Changes which template a question gets
        """
        composer = cls()
        composer._strategy = RandomTemplate(templates=list(templates))
        composer._mode = "random"
        composer._seed = seed
        return composer

    @classmethod
    def by_example(cls, templates: Sequence[dict[str, Any]], embedder: Any) -> Fixed:  # noqa: ANN401  # duck-typed embedder
        """Choose the template whose example questions are closest to the question.

        :param templates: Each ``{"template": ..., "examples": [question, ...]}``
        :param embedder: A loaded embedding model with ``encode(texts)``, such as a SentenceTransformer
        """
        composer = cls()
        composer._strategy = QuestionSpecificTemplate(templates=list(templates), embedder=embedder)
        composer._mode = "question_specific"
        return composer

    @override
    def _call(self, options: AnswerOptions) -> tuple[TransformConfig, TemplateStrategy]:
        strategy = self._strategy or StaticTemplate(
            self._template or f"{options.text.fallback_intro}\n\n[DISPLAY_SPANS]"
        )
        return _config(options, template_mode=self._mode, seed=self._seed), strategy


class Fields(Composer):
    """The developer's plan: fixed text, labels and field items the extractor fills. No LLM writes it.

    Each field item is a named question; the extractor finds its spans in the chunks. Any
    extractor works, a decision model such as Vela included.
    """

    def __init__(self, plan: AnswerPlan) -> None:
        """Build the composer.

        :param plan: The plan of every answer
        """
        self.plan = plan

    @override
    def _call(self, options: AnswerOptions) -> tuple[TransformConfig, TemplateStrategy]:
        return _config(options, answer_plan=self._plan_config(options, plan=self.plan)), StaticTemplate()


class LLMPlan(Composer):
    """The LLM chooses, orders and labels the quotes as a JSON plan, which the library validates.

    The LLM never writes quote text. With ``leads=True`` it also writes a short sentence before
    each quote; those sentences are its own words.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        prompt: str | None = None,
        system_prompt: str | None = None,
        leads: bool = False,
    ) -> None:
        """Build the composer.

        :param llm_client: The LLM that writes the plan
        :param prompt: A Jinja2 prompt of your own instead of the bundled ``template/plan``. It gets
            question, candidates_block, n_candidates, max_items, max_support, answer_language and
            leads; any other variable raises ConfigurationError.
        :param system_prompt: A system message for the plan call
        :param leads: Let the LLM write a sentence before each quote
        """
        self.llm_client = llm_client
        self.prompt = prompt
        self.system_prompt = system_prompt
        self.leads = leads
        # Built here, so a bad prompt fails now and not at the first call
        ContextualTemplate(llm_client, plan_prompt=prompt)

    @override
    def _call(self, options: AnswerOptions) -> tuple[TransformConfig, TemplateStrategy]:
        strategy = ContextualTemplate(
            self.llm_client,
            plan_prompt=self.prompt,
            system_prompt=self.system_prompt,
            plan_text=options.text,
        )
        plan = self._plan_config(options, leads=self.leads)
        return _config(options, template_mode="contextual", answer_plan=plan), strategy


class LLMTemplate(Composer):
    """The LLM writes the answer as free text with ``[SPAN_n]`` placeholders for the quotes.

    The most free composer: the text around the quotes is the LLM's own. The library fills the
    placeholders with the quotes; quote text is never the LLM's.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        prompt: str | None = None,
        system_prompt: str | None = None,
    ) -> None:
        """Build the composer.

        :param llm_client: The LLM that writes the template
        :param prompt: A Jinja2 prompt of your own instead of the bundled ones. It gets question,
            n_spans, citation_count, spans_block and span_preview.
        :param system_prompt: A system message for the template call
        """
        self.llm_client = llm_client
        self.prompt = prompt
        self.system_prompt = system_prompt

    @override
    def _call(self, options: AnswerOptions) -> tuple[TransformConfig, TemplateStrategy]:
        text = options.text
        strategy = ContextualTemplate(
            self.llm_client,
            template_prompt=self.prompt,
            system_prompt=self.system_prompt,
            template_preview_chars=None,  # the LLM sees whole quotes
            citation_refs_line=f"{text.references_label} [CITATION_REFS]",
            fallback_template=f"{text.fallback_intro}\n\n[DISPLAY_SPANS]\n\n{text.references_label} [CITATION_REFS]",
        )
        return _config(options, template_mode="contextual"), strategy
