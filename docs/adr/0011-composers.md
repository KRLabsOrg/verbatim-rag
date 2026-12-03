# Composers: one pipeline from spans to answer

Answer plans (ADR 0007), the one renderer (ADR 0008), field plans (ADR 0010) and leads were added next to the template modes, not in their place. A review of the code at `8ffd4dc` found:

- Four paths lead to an answer. Placeholder templates go template → layout → render and then through `ResponseBuilder.clean_answer`, which can change span text. LLM plans and developer plans go plan → layout → render. The structured mode runs in `verbatim_rag` with its own numbering and ignores `citation_format`.
- One setting lives in several places. The citation mode and format are set on `TransformConfig`, three strategies, `TemplateFiller` and `RenderOptions`, with a hidden precedence rule. Fixed texts and the answer language are set in at least nine places (`PlanText`, `plan_text`, `citation_refs_line`, `fallback_template`, English defaults in four strategies). Five settings limit counts (`max_display_spans`, `max_items`, `max_candidates`, `RestItem.max`, `FieldItem.max_spans`).
- These overlaps cause bugs. With `PlanConfig(text=german)` the LLM is not asked for German, and its fallback intro is English. An unknown `default_mode` silently becomes static.
- A `TemplateManager` is required even for a field plan, which uses no template. `template_mode` also decides whether the LLM writes a plan. The contextual strategy has 12 settings that can only be set by replacing `tm.strategies["contextual"]`. The manager keeps mutable state (current mode, template cache, `save`/`load`) next to a Transformer that takes its config per call.

The new core is small: `plan.py`, `render.py` and the plan part of `transformer.py` come to about 750 lines. Most of the rest is mode switching, duplicated sync and async code, and compatibility layers.

## Decision

**One pipeline.** Every answer goes through the same steps:

```
spans ──► composer ──► layout ──► render(spans, options) ──► Answer
```

A composer decides the shape of the answer and returns a layout. `render` is the only code that writes span text and citation markers, and it never changes span text.

**Composers differ in who shapes the answer, and how freely.** They are ordered from strict to free:

| Composer | Who shapes the answer | Replaces |
|---|---|---|
| `Fixed(template)` | The developer: a placeholder template, or one chosen from several by question | static, random and question_specific modes |
| `Fields(plan)` | The developer: a plan with field items, which the extractor fills | `PlanConfig(plan=...)`, field plans, the structured mode |
| `LLMPlan(client)` | The LLM chooses, orders and labels the quotes as a JSON plan, which the library validates | contextual mode with `answer_plan` |
| `LLMPlan(client, leads=True)` | As above, and the LLM writes a sentence before each quote | `PlanConfig(leads=True)` |
| `LLMTemplate(client)` | The LLM writes free text with `[SPAN_n]` placeholders | contextual mode without a plan |

Every capability stays. The extractor and the composer are independent: any extractor (LLM, local model, decision model in memory or on a server) works with any composer.

**One place for the settings of an answer.** `AnswerOptions` holds:

- `text: AnswerText`: the language and every fixed text (intro, references label, no evidence, fallback). It replaces `PlanText`, `plan_text`, `citation_refs_line`, `fallback_template` and the English defaults in the strategies.
- `citation_mode` and `citation_format`.
- `max_quotes`, `max_candidates` and `max_support`: one set of limits for every composer. `RestItem.max` and `FieldItem.max_spans` stay, because they limit one item.
- `compact_quotes`, with one default for every composer.

A composer has no settings of these kinds. The LLM composers take their client, their prompt and their own switches (`leads`).

**A stateless Transformer.**

```python
answer = Transformer(extractor, composer=LLMPlan(client), options=AnswerOptions(...)).transform(question, chunks)
```

`transform(question, chunks, composer=..., options=...)` overrides both for one call. There is no manager, no current mode, no template cache and no saved state. The core is async; the sync methods are thin wrappers around it.

## Migration

The work is done in steps on `feat/layout-templates`. Each step leaves the tests passing.

0. Fix the bugs that don't change valid output, and the documentation: the language of LLM plans, a warning for an unknown `default_mode`, and the places where the ADRs and the guide differ from the code.
1. Add `AnswerOptions` and `AnswerText`. The old settings are mapped to them.
2. Add the composer interface and the five composers around the existing code. `TemplateManager` and `template_mode` become a compatibility layer that builds a composer.
3. Replace the structured mode by `Fields`.
4. Merge the sync and async code paths, split `extractors.py` into modules, and move the training code (`extractor_models/`, about 1,400 lines) out of the runtime package.

Nothing that works today stops working. The old API (`TemplateManager`, `template_mode`, the strategies, `PlanConfig`, `PlanText`, the structured mode) keeps its behaviour and its output through the compatibility layer. Each old entry point warns with `VerbatimDeprecationWarning` and names its new form, and the guide gets a migration section with the old and the new code side by side. The old path gets bug fixes, but no change of its output for valid use. It is removed only in a later release, after at least one release with the warnings; the version numbers are decided at release time. Fixes that change output, such as span text that `clean_answer` alters, are made in the new pipeline only.

**Status.** Steps 0 to 2 are done. The composers build the settings of the existing plan and placeholder paths, so their answers are the same as the older form's for the same settings (a test checks this). Removing the strategies and the manager from those paths, so that the composers lay out the answer themselves, is the next part of step 2.

## Consequences

- A developer learns one pipeline, five composers and one options object, instead of template modes, strategies, a manager and three configuration objects.
- Strictness is explicit in the composer name. An application can offer the levels as a choice (for example a slider from `Fields` to `LLMTemplate`) without knowing how each is built.
- `PlanText`, `TemplateManager`, the strategy classes and the structured mode stay until the release that removes the compatibility layer. New code does not use them.
