"""Lightweight, RAG-agnostic core for verbatim transformation.

This subpackage provides:
- Transformer: question + chunks -> cited answer built from the chunks' text (sync/async/streaming)
- Composers (ADR 0011): who shapes the answer, from strict to free: Fixed, Fields, LLMPlan,
  LLMTemplate; AnswerOptions and AnswerText hold the settings they share
- Extractors: LLMSpanExtractor, DecisionModelExtractor (a decision model such as Vela)
- VerbatimTransform: deprecated, question + context dicts -> QueryResponse over a Transformer
- RAGProvider (interface): minimal retrieval contract (no index/Milvus deps)
- UniversalDocument: simple context container
- @verbatim_enhance decorator: drop-in enhancement for existing RAG fns
- CLI: `verbatim-enhance` for batch processing JSON(L)
"""

from verbatim_core._deprecation import VerbatimDeprecationWarning
from verbatim_core.compose import AnswerOptions, Composer, Fields, Fixed, LLMPlan, LLMTemplate
from verbatim_core.decision_models import DecisionModelExtractor, LocalDecisionModel, RemoteDecisionModel
from verbatim_core.enhance import verbatim_enhance
from verbatim_core.errors import ConfigurationError, InvalidInputError, UpstreamError, VerbatimError
from verbatim_core.extractors import LLMSpanExtractor
from verbatim_core.llm_client import LLMClient
from verbatim_core.plan import AnswerPlan, AnswerText, FieldItem, PlanSection, QuoteItem, ReferencesItem, RestItem
from verbatim_core.providers import RAGProvider
from verbatim_core.transform import VerbatimTransform, verbatim_query, verbatim_query_async
from verbatim_core.transformer import AnswerEvent, SpansEvent, TransformConfig, Transformer, TransformEvent
from verbatim_core.types import Answer, AnswerCitation, Chunk, ExtractedSpan, Extraction, ResultWarning, Span, Usage
from verbatim_core.universal_document import UniversalDocument

__all__ = [
    "Answer",
    "AnswerCitation",
    "AnswerEvent",
    "AnswerOptions",
    "AnswerPlan",
    "AnswerText",
    "Chunk",
    "Composer",
    "ConfigurationError",
    "DecisionModelExtractor",
    "ExtractedSpan",
    "Extraction",
    "FieldItem",
    "Fields",
    "Fixed",
    "InvalidInputError",
    "LLMClient",
    "LLMPlan",
    "LLMSpanExtractor",
    "LLMTemplate",
    "LocalDecisionModel",
    "PlanSection",
    "QuoteItem",
    "RAGProvider",
    "ReferencesItem",
    "RemoteDecisionModel",
    "RestItem",
    "ResultWarning",
    "Span",
    "SpansEvent",
    "TransformConfig",
    "TransformEvent",
    "Transformer",
    "UniversalDocument",
    "UpstreamError",
    "Usage",
    "VerbatimDeprecationWarning",
    "VerbatimError",
    "VerbatimTransform",
    "verbatim_enhance",
    "verbatim_query",
    "verbatim_query_async",
]
