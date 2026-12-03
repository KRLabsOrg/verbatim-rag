# Verbatim Core (Extractor)

The `verbatim_core` package provides RAG-agnostic verbatim span extraction. It works with any retrieval system -- you provide the question and context, it returns grounded answers with citations.

## Transformer

Writes a cited answer from a question and chunks you pass in, without an index. An extractor finds the spans, and a composer lays out the answer ([ADR 0011](https://github.com/KRLabsOrg/verbatim-rag/blob/main/docs/adr/0011-composers.md)):

```python
from verbatim_core import AnswerOptions, Chunk, LLMClient, LLMPlan, LLMSpanExtractor, Transformer

client = LLMClient(model="gpt-4o-mini")
transformer = Transformer(LLMSpanExtractor(client), composer=LLMPlan(client), options=AnswerOptions(max_quotes=5))

answer = transformer.transform(
    "What methodology was used?",
    [
        Chunk(id="methods", text="We used a mixed-methods approach combining surveys and interviews."),
        Chunk(id="sample", text="The sample size was 500 participants across 3 hospitals."),
    ],
)
print(answer.text)
for citation in answer.citations:
    print(citation.number, citation.type, citation.chunk_id, citation.start, citation.end)
```

### Composers

A composer decides who shapes the answer, and how freely. Quote text always comes from the chunks; only the text around the quotes differs. From strict to free:

| Composer | Who shapes the answer |
|---|---|
| `Fixed(template)` | You: a placeholder template. `Fixed.any_of(templates)` chooses one by the question, `Fixed.by_example(templates, embedder)` the one whose example questions are closest. `Fixed()` shows the intro of `AnswerText`, then the quotes. |
| `Fields(plan)` | You: a plan of field items, each a named question the extractor answers from the chunks. Works with any extractor, a decision model such as Vela included. See [Field Plans](#field-plans). |
| `LLMPlan(client)` | The LLM chooses, orders and labels the quotes as a JSON plan, which the library validates. See [Answer Plans](#answer-plans). |
| `LLMPlan(client, leads=True)` | As above, and the LLM writes a short sentence before each quote. |
| `LLMTemplate(client)` | The LLM writes free text with `[SPAN_n]` placeholders, which the library fills with the quotes. |

Any extractor works with any composer. `LLMPlan` and `LLMTemplate` take your own Jinja2 `prompt` and a `system_prompt`.

`AnswerOptions` holds what every composer shares:

```python
from verbatim_core import AnswerOptions, AnswerText

options = AnswerOptions(
    text=AnswerText(  # the language and the fixed texts of the answer
        language="German",  # the LLM writes its intro, labels and leads in it
        fallback_intro="Die Quellen enthalten dazu folgende Aussagen:",
        references_label="Weitere Belege:",
        no_evidence="Keine Belegstelle gefunden.",
    ),
    citation_mode="inline",  # or "hidden"
    citation_format="[{number}]",  # with {number} and {span_id}
    max_quotes=6,  # the quotes the answer shows; the other spans are cited for reference only
    max_candidates=20,  # the spans an LLM plan chooses from
    max_support=2,  # further sources an LLM plan cites next to a quote
    compact_quotes=True,  # quotes of a plan without the source page's line breaks
    show_references=False,  # list the spans a plan doesn't show after the answer
)
```

A call can pass its own `composer` and `options`, so one transformer can serve concurrent requests with different settings.

### The older form: templates and a config

`Transformer(extractor, templates, config=TransformConfig(...))` with a `TemplateManager` works as before and gives the same answers. The rest of this guide's template sections describe it. New code should use composers:

| Older form | Composer |
|---|---|
| `TransformConfig(template_mode="static")`, `tm.use_static_mode(template=t)` | `Fixed(t)` |
| `template_mode="random"` with templates and `seed` | `Fixed.any_of(templates, seed=...)` |
| `template_mode="question_specific"` | `Fixed.by_example(templates, embedder)` |
| `template_mode="contextual"` | `LLMTemplate(client)` |
| `template_mode="contextual", answer_plan=PlanConfig(...)` | `LLMPlan(client)` with `AnswerOptions` |
| `answer_plan=PlanConfig(plan=AnswerPlan(...))` | `Fields(plan)` |
| `PlanText`, `ContextualTemplate(plan_text=...)`, `citation_refs_line`, `fallback_template` | `AnswerOptions(text=AnswerText(...))` |
| `max_display_spans`, `PlanConfig.max_items` | `AnswerOptions(max_quotes=...)` |
| `citation_mode`, `citation_format` on the config or a strategy | `AnswerOptions(citation_mode=..., citation_format=...)` |

`AnswerText` is the class `PlanText` was; the old name still works. With a composer, repeated spans (the same sentence in two textbooks) are always left out before the quotes are chosen.

Each span of the answer gets one citation, which points at the span by chunk id and offsets. The first `max_quotes` (`max_display_spans` in the older form) spans fill the template, and the citations of the spans the answer shows are marked `display`; the others are cited for reference only. In random template mode the template is chosen by the question and the config's `seed`, so the same question gets the same template. `answer.usage` lists the extractor's work and, when a template LLM ran, the LLM's, and `answer.warnings` says what made the answer less complete, such as a quote that couldn't be located or a template that fell back to the fallback template.

A `composer` and `options` (or, in the older form, a `config`) passed to a call replace the transformer's for that call only, so one transformer can serve concurrent requests. `atransform` is the async version. `stream` and `astream` yield a `spans` event once the spans are extracted, then an `answer` event with the same `Answer` that `transform` returns:

```python
for event in transformer.stream(question, chunks):
    if event.type == "spans":
        show_sources(event.spans)
    else:
        show_answer(event.answer)
```

`ResponseBuilder().build_from_answer(question, answer, chunks)` turns an `Answer` into the `QueryResponse` that `VerbatimTransform` returns, with each cited span highlighted in its chunk.

Structured template mode is not available in the `Transformer`; use `VerbatimRAG` for structured answers.

## VerbatimTransform

Deprecated since 0.3.0, and removed in 0.5.0: use the `Transformer`. [Migrating to 0.3.0](../migration.md) maps each old entry point to its replacement. `VerbatimTransform` turns the context items into chunks with positional ids (`ctx_0`, `ctx_1`, ...), answers with a `Transformer`, and returns the answer as a `QueryResponse`. The same with a `Transformer`:

```python
from verbatim_core import Chunk, TransformConfig, Transformer
from verbatim_core.extractors import LLMSpanExtractor
from verbatim_core.llm_client import LLMClient
from verbatim_core.response_builder import ResponseBuilder
from verbatim_core.templates import TemplateManager

client = LLMClient()
transformer = Transformer(
    LLMSpanExtractor(client),
    TemplateManager(llm_client=client),
    config=TransformConfig(template_mode="contextual"),
)

chunks = [
    Chunk(
        id=f"ctx_{i}",
        text=item["content"],
        metadata={"title": item.get("title", ""), "source": item.get("source", "")},
    )
    for i, item in enumerate(context)
]
answer = transformer.transform(question, chunks)
response = ResponseBuilder().build_from_answer(question, answer, chunks)
```

### Context Format

Context items can be:

- **Dicts** with `"content"` (or `"text"`), plus optional `"title"`, `"source"`, `"metadata"`
- **Objects** with a `.text` attribute (e.g., search results from any vector store)

An item of another shape raises `InvalidInputError` with `param` naming it, such as `context[3]`: the code `missing_field` for a dict without `"content"` or `"text"`, and `invalid_value` otherwise.

## Choosing an Extractor

Every extractor implements `SpanExtractor`: `extract` and `aextract` return an `Extraction` with spans at offsets in their chunk, so any of them works in a `Transformer`, and all of them fill field items (`extract_fields`). They differ in what runs, what a span's score means, and what each is good at.

| Extractor | Runs | Score | Use it for |
|---|---|---|---|
| `LLMSpanExtractor` | any OpenAI-compatible LLM | always 1.0 | any language and domain without a model of your own; the LLM quotes, the quotes are located in code |
| `ModelSpanExtractor` | a ModernBERT highlighter, in memory, CPU or GPU | the model's probability | English evidence, fast and cheap; best where it was trained (ACL-Verbatim) |
| `SemanticHighlightExtractor` | a sentence or token highlighter, in memory | the model's probability | sentence-level highlighting |
| `DecisionModelExtractor` | a decision model such as Vela 2.0, in memory (GPU) or on a server | the model's probability | 17 languages and long chunks (16K tokens); field plans, where every field is a span question and all fields of a chunk take one call |

A decision model answers open questions zero-shot, so on a domain a highlighter was trained for, the highlighter can be better: on held-out ACL-Verbatim evidence Vela-2.0-4B reaches 24.4 word-F1, `acl-verbatim-modernbert` 53.4 (from the model cards, different protocols). Measure on your own questions before you switch. Use Vela-2.0-0.8B or larger. The 0.3B encoder has no broad span head and reads all questions of a call in one sequence: in a check it returned spans unrelated to the question (number fragments of another chunk) and filled an empty checklist field with another field's span. Vela's spans are short answer phrases ("GFR < 30 ml/min"), not whole sentences. On a CPU, the 0.8B model takes about 6 s per chunk.

## LLMSpanExtractor

Extracts verbatim spans from chunks using an LLM. The LLM quotes the text of each chunk that answers the question, and each quote is located in its chunk. A span's text is always the chunk's own text at the span's offsets.

```python
from verbatim_core import Chunk
from verbatim_core.extractors import LLMExtractConfig, LLMSpanExtractor
from verbatim_core.llm_client import LLMClient

extractor = LLMSpanExtractor(
    LLMClient(model="gpt-4o-mini"),
    config=LLMExtractConfig(
        extraction_mode="auto",  # batch for small inputs, individual for large
        batch_size=5,
        span_match_mode="fuzzy",  # "exact" or "fuzzy"
        fuzzy_threshold=0.8,
    ),
)

extraction = extractor.extract(
    "What methodology was used?",
    [
        Chunk(id="methods", text="We used a mixed-methods approach combining surveys and interviews."),
        Chunk(id="sample", text="The sample size was 500 participants across 3 hospitals."),
    ],
)
for span in extraction.spans:
    print(span.chunk_id, span.start, span.end, span.text)
```

`extract` returns an `Extraction`: the spans with their chunk ids, offsets and scores, the usage of the call (the model, the chunks and characters, the LLM calls and, where the LLM service reports them, the tokens) and its warnings. `aextract` is the async version and makes its LLM calls concurrently. A `config` passed to `extract` replaces the extractor's default config for that call.

Every span has the score 1.0: the LLM extracts without a score.

A quote that can't be located in its chunk is dropped and reported in `extraction.warnings` with the code `quote_not_found`. A failed LLM call raises, and the whole extraction fails: an `UpstreamError` for a timeout, a connection error, a rate limit, a server error or a reply that can't be read, and a `ConfigurationError` when the LLM service rejects the API key, the model or the account's quota.

`extract_spans`, which returns the span texts keyed by chunk text, is deprecated. Unlike `extract`, it tolerates failed LLM calls: a chunk whose call fails yields no spans.

## DecisionModelExtractor

Extracts spans with a decision model, such as [Vela 2.0](https://huggingface.co/collections/vllm-sr/vela-20), which returns spans with their offsets and a probability ([ADR 0009](../adr/0009-decision-model-extractor.md)). It asks one span question per chunk: which spans of the chunk answer the question. The model runs in memory or on a server.

```python
from verbatim_core.decision_models import DecisionModelConfig, DecisionModelExtractor

# In memory, with torch and transformers in the versions the model card names. The model's own
# code runs (trust_remote_code): pin a revision you have checked.
extractor = DecisionModelExtractor.from_pretrained("vllm-sr/Vela-2.0-4B", device="cuda", revision="<commit>")

# On a server that speaks POST /v1/systemone, such as Vela's vela2_serve.py
extractor = DecisionModelExtractor.from_url(
    "http://127.0.0.1:8001",
    "vllm-sr/Vela-2.0-4B",
    api_key=None,  # sent as a bearer token when given
    model_version="<commit>",  # for the usage of a call
    config=DecisionModelConfig(threshold=0.5),  # None keeps the model's calibrated threshold
)

extraction = extractor.extract("How tall is the arch?", chunks)
```

A span's probability is its score. A span whose offsets don't hold the text the model returned is dropped with the warning `span_offsets_mismatch`. `DecisionModelConfig` also sets the span question: `instructions`, `label` and `description`.

Any other backend is an object with `model_id`, `model_version` and `system_one(state, questions)`, and optionally an async `asystem_one`: pass it as `DecisionModelExtractor(backend)`. `RemoteDecisionModel` takes your own httpx clients for proxies or certificates.

Server errors raise the library's errors: a rejected key `ConfigurationError`, a chunk too long for the model `InvalidInputError` (`input_too_long`), a timeout, a failed connection, 429 or 5xx a retryable `UpstreamError`.

## Fuzzy Span Matching

By default, a quote must match its chunk exactly. For documents with OCR artifacts, encoding issues (e.g. corrupted umlauts), or minor formatting differences, enable fuzzy matching in the extractor's config:

```python
extractor = LLMSpanExtractor(
    client,
    config=LLMExtractConfig(
        span_match_mode="fuzzy",
        fuzzy_threshold=0.8,  # 0-1, higher = stricter matching
    ),
)
```

In fuzzy mode:

- The first exact occurrence of a quote is tried first
- If there is none, `rapidfuzz` finds the best fuzzy alignment in the chunk, the earliest on a tie
- The span is the **chunk's own text** at that alignment, not the LLM's version
- Quotes below the threshold are dropped and reported in the warnings

This is particularly useful for medical documents, scanned PDFs, or any text that may have been through lossy format conversions.

## Custom Extraction Prompts

You can provide a custom extraction prompt to control what the LLM extracts. Prompts use [Jinja2](https://jinja.palletsprojects.com/) syntax with `{{ question }}` and `{{ documents }}` variables:

```python
custom_prompt = """Extract key findings from the documents.

Question: {{ question }}

Documents:
{{ documents }}

Return a JSON object mapping doc IDs to span arrays."""

extractor = LLMSpanExtractor(client, config=LLMExtractConfig(extraction_prompt=custom_prompt))
```

You can also pass an optional `system_prompt` to set the LLM's persona. It is sent only with a custom extraction prompt:

```python
extractor = LLMSpanExtractor(
    client,
    config=LLMExtractConfig(
        extraction_prompt=custom_prompt,
        system_prompt="You are a medical expert extracting clinical information.",
    ),
)
```

## Prompt Bank

Verbatim-core ships with built-in prompt templates that can be loaded, inspected, and used as starting points for custom prompts:

```python
from verbatim_core.prompts import load_prompt, list_prompts

# List available prompts
list_prompts()
# ['extraction/default', 'extraction/structured', 'template/aggregate',
#  'template/fallback', 'template/per_fact', 'template/plan']

# Load a prompt template (raw, unrendered)
template = load_prompt("extraction/default")

# Load and render with variables
rendered = load_prompt("extraction/default", question="What is X?", documents="...")
```

Prompts are Jinja2 templates supporting variables (`{{ var }}`), conditionals (`{% if %}...{% endif %}`), and any other Jinja2 features. Literal braces (e.g. in JSON examples) pass through without escaping.

The built-in prompts of extraction, template generation, answer plans and the fallback template load from the prompt bank. A few texts are still written in Python: the prompt that writes random-mode templates, the fallback template of `ContextualTemplate` and the English default templates of the static, random and question-specific modes.

## Template System

Controls how extracted spans are formatted into responses.

A `TemplateManager` holds the templates of each mode. Its constructor arguments, such as `default_mode`, describe its `config`, a `TransformConfig`. A `Transformer` built without a `config` uses the template manager's as its default. To choose the template mode, citation mode or citation format, pass a `TransformConfig` to the `Transformer` or to one call. The setters `set_mode`, `set_citation_mode` and `set_citation_format` are deprecated: they change the manager's config, which every transformer using it without its own config shares.

### Static Templates

Fast, deterministic -- no LLM calls. Static mode is the recommended choice for pipeline and tool-chain use cases where output is consumed by downstream tools or agents.

The default template frames output transparently as an unordered list of verbatim excerpts with no synthesis or ranking implied, avoiding misleading machine consumers:

```python
from verbatim_core.templates import TemplateManager

tm = TemplateManager(default_mode="static")
tm.use_static_mode(template="## Findings\n\n[DISPLAY_SPANS]")
```

### Contextual Templates

LLM-generated templates tailored to each question:

```python
from verbatim_core.llm_client import LLMClient

client = LLMClient()
tm = TemplateManager(llm_client=client, default_mode="contextual")
```

With up to 8 shown spans the LLM writes one placeholder per span, with more one aggregate placeholder; citation-only spans don't count. A custom prompt (`ContextualTemplate(client, template_prompt=...)`) gets the variables `question`, `n_spans`, `citation_count`, `spans_block` (every quote, numbered) and `span_preview` (the start of the first three) whichever kind of template the call asks for. Any other variable renders empty, as before, and is logged as a warning by `verbatim_core.prompts`.

The strategy adds two fixed texts of its own, in English by default. For answers in another language, set both:

```python
from verbatim_core.templates.contextual import ContextualTemplate

tm.strategies["contextual"] = ContextualTemplate(
    client,
    template_prompt=german_prompt,
    # added when the template leaves out [CITATION_REFS] although there are citation-only spans;
    # None adds nothing, and those spans appear only in the answer's citations
    citation_refs_line="Weitere Belege: [CITATION_REFS]",
    # used when the LLM can't write a template; a line with [CITATION_REFS] is left out
    # when there are no citation-only spans
    fallback_template="Die Quellen enthalten dazu folgende Aussagen:\n\n[DISPLAY_SPANS]\n\nWeitere Belege: [CITATION_REFS]",
)
```

A template may leave out spans: a per-span template that shows `[SPAN_2]` but not `[SPAN_1]` is used as written, and the spans it leaves out are cited for reference only.

### Answer Plans

With `TransformConfig(answer_plan=PlanConfig())`, contextual mode writes an answer plan instead of placeholder text ([ADR 0007](https://github.com/KRLabsOrg/verbatim-rag/blob/main/docs/adr/0007-answer-plans.md), [ADR 0008](https://github.com/KRLabsOrg/verbatim-rag/blob/main/docs/adr/0008-one-renderer.md)). The LLM gets up to `max_candidates` spans (default 20) in full, numbered, and returns JSON through structured output: an intro, sections with labels, and items that each name the spans of one claim. It writes no quote text. The library validates the plan (no unknown or repeated spans, at most `max_items` items), renders it to markdown with citations numbered in the order they appear, and returns it as `answer.plan`, whose span numbers are places in `answer.spans` (from 1). If the LLM fails or no valid item remains, the answer shows the first candidates and has the warning `template_fallback`.

`PlanText` sets the language: its name, which the bundled prompt asks the intro and labels in (the language of the quotes by default), and the fixed texts of the renderer. `PlanConfig` holds the settings:

```python
from verbatim_core import Transformer, TransformConfig
from verbatim_core.plan import PlanConfig, PlanText
from verbatim_core.templates.contextual import ContextualTemplate

german = PlanText(
    language="German",
    fallback_intro="Die Quellen enthalten dazu folgende Aussagen:",
    references_label="Weitere Belege:",
    no_evidence="Keine Belegstelle gefunden.",
)
tm.strategies["contextual"] = ContextualTemplate(
    client,
    plan_text=german,
    # plan_prompt="...",  # optional own prompt for the JSON plan, with the variables question,
    #                     # candidates_block, n_candidates, max_items, max_support, answer_language, leads
)
transformer = Transformer(
    extractor,
    tm,
    config=TransformConfig(
        template_mode="contextual",
        answer_plan=PlanConfig(
            max_candidates=20,  # the spans the LLM chooses from
            max_items=6,  # the quotes the answer shows
            max_support=2,  # further sources cited next to a quote
            compact_quotes=True,  # without the line breaks and indentation of the source page
            show_references=False,  # True lists the unused spans after the answer
        ),
    ),
)
```

An answer for "Dosierung Rivaroxaban bei Niereninsuffizienz" then reads:

```markdown
Zur Dosierung von Rivaroxaban bei eingeschränkter Nierenfunktion:

**Dosierung**
- [1] CrCl 15-49 ml/min: 15 mg einmal täglich. [3]
- [2] Kontraindiziert bei CrCl < 15 ml/min.
```

where [3] is a second source for the first quote. The citations keep the exact span text. With `answer_plan`, a `template_prompt` is not used: it belongs to placeholder templates.

`PlanConfig(leads=True)` lets the LLM write a short sentence before each quote (`QuoteItem.lead`), so the answer reads as text with the quotes in it; a section with leads is laid out as paragraphs. The leads are the LLM's own words: in a test on medical questions some stated things the quote doesn't say, so leave them off where every statement must be a quote.

### Field Plans

A plan can also come from you ([ADR 0010](https://github.com/KRLabsOrg/verbatim-rag/blob/main/docs/adr/0010-field-plans.md)): `PlanConfig(plan=AnswerPlan(...))` answers every question with that plan, in any template mode, and no LLM writes one. Its field items are questions the extractor answers from the documents, such as the rows of a checklist:

```python
from verbatim_core.plan import AnswerPlan, FieldItem, PlanConfig, PlanSection, PlanText, RestItem

checklist = AnswerPlan(
    intro="Prüfung:",
    sections=[
        PlanSection(
            items=[
                FieldItem(name="Indikation", question="What is the drug indicated for?"),
                FieldItem(name="Kontraindikationen", question="When must the drug not be given?", required=True),
                FieldItem(name="Dosierung", question="What is the dose?", max_spans=3),
            ]
        ),
        PlanSection(label="Weitere Quellen", items=[RestItem(max=3)]),  # spans of the user's question
    ],
)
transformer = Transformer(
    extractor,
    tm,
    config=TransformConfig(
        answer_plan=PlanConfig(plan=checklist, text=PlanText(no_evidence="Keine Belegstelle gefunden.")),
    ),
)
answer = transformer.transform("Metformin", chunks)
fields = {name: [span.model_dump() for span in spans] for name, spans in answer.field_spans().items()}
```

Each field shows its name in bold and its spans, highest score first, at most `max_spans`. An empty required field shows `PlanText.no_evidence`, and an empty optional field is left out. `answer.field_spans()` gives each field's spans by name: their text, chunk id, offsets and score. A plan of field items only doesn't extract the user's question.

Every extractor fills fields: by default each field's question is extracted on its own. `DecisionModelExtractor` asks all fields in one model call per chunk, with the user's question as the request.

Placeholder templates and plans are filled by the same renderer (`verbatim_core.render`), so every template mode writes span text and citation markers the same way.

### Random Templates

Chooses a template from a pool by the question, so the same question always gets the same template. A `seed` in the `TransformConfig` changes the choice:

```python
from verbatim_core import TransformConfig

transformer.transform(question, chunks, config=TransformConfig(template_mode="random", seed=7))
```

### Question-Specific Templates

Pairs each template with example questions and chooses the template whose example is closest to the question. An embedding model compares them: pass any loaded model with an `encode(texts)` method, such as a `SentenceTransformer`, as `embedder`:

```python
from sentence_transformers import SentenceTransformer

templates = [
    {"template": "## Methods\n\n[RELEVANT_SENTENCES]", "examples": ["What methods were used?"]},
    {"template": "## Results\n\n[RELEVANT_SENTENCES]", "examples": ["What did they find?"]},
]
tm = TemplateManager()
tm.use_question_specific_mode(templates, embedder=SentenceTransformer("all-MiniLM-L6-v2"))
```

`QuestionSpecificTemplate.from_pretrained(model_name, templates=templates)` loads the model and builds the templates in one step. The examples are embedded when the templates are built, and each question when it is answered, so no call loads a model.

### Template Placeholders

- `[DISPLAY_SPANS]` -- all display spans aggregated
- `[SPAN_1]`, `[SPAN_2]`, ... -- individual span placeholders
  (`[FACT_N]` is the pre-0.2.7 name and still works in stored templates)
- `[CITATION_REFS]` -- citation-only reference numbers

A span with blank lines inside, such as between the entries of a list in a PDF, that fills a placeholder in a markdown list item stays in that item: the blank lines become backslash hard line breaks, and its lines are indented to the item's content. Only whitespace changes. Every other span, outside list items, without blank lines, or a table, is filled as before.

### Repeated Spans

Different sources often say the same thing in the same words. With `TransformConfig(drop_repeated_spans=True)`, a span whose words (letters and digits, ignoring case) are the same as, or part of, those of an earlier span is left out before the shown spans are chosen, so it doesn't take a place in the answer. `answer.spans` still has every extracted span. It is off by default, because it changes which spans an answer cites.

### Linked Citations

By default, citations are appended as a flat list at the end. With linked citations, each display span can reference the specific sources that back it:

```python
display_spans = [
    {
        "text": "Treatment X showed 30% improvement over baseline.",
        "citation_ids": ["v1", "v3"],  # links to specific citation spans
    }
]
citation_spans = [
    {"text": "Table 2: Treatment X results...", "citation_id": "v1"},
    {"text": "Secondary outcomes were...", "citation_id": "v2"},
    {"text": "The 30% figure was significant (p<0.01).", "citation_id": "v3"},
]
```

Output with inline citations:

```
[1] Treatment X showed 30% improvement over baseline. [2] [4]
```

Each claim maps directly to its supporting sources. When linked citations are present, the flat `[CITATION_REFS]` placeholder is automatically suppressed to avoid double-referencing.

## @verbatim_enhance Decorator

Wrap any existing RAG function to add verbatim grounding:

```python
from verbatim_core import verbatim_enhance

@verbatim_enhance(max_display_spans=5)
def my_rag_function(question: str) -> list[dict]:
    # Your existing retrieval logic
    return [{"content": "Retrieved text...", "title": "Source"}]

response = my_rag_function("What is X?")
```

## CLI

Process JSON/JSONL files from the command line:

```bash
verbatim-enhance --input queries.jsonl --output results.jsonl
```

## Custom LLM Endpoints

Use any OpenAI-compatible API:

```python
from verbatim_core.llm_client import LLMClient

client = LLMClient(
    model="my-model",
    api_base="http://localhost:8080/v1",
)
```

The `complete()` method also supports an optional `system_prompt`:

```python
response = client.complete(
    prompt="Extract spans from this text...",
    json_mode=True,
    system_prompt="You are a helpful assistant.",
)
```
