"""MarkdownChunkerProvider keeps every section of a document, whatever its heading level."""

import pytest

verbatim_rag = pytest.importorskip("verbatim_rag")

from verbatim_rag.chunker_providers import MarkdownChunkerProvider  # noqa: E402

GUIDE = """# Guide

Intro.

## Dosage

Adults take one.

##### Children

Not for children under 12.

###### Exceptions

Ask a doctor.

## Storage

Keep dry.
"""


def _raw(text, **options):
    return [raw for raw, _ in MarkdownChunkerProvider(**options).chunk(text)]


def test_a_section_below_the_split_levels_stays_in_the_chunk_it_is_nested_in():
    chunks = MarkdownChunkerProvider().chunk(GUIDE)

    assert len(chunks) == 3
    raw, enhanced = chunks[1]
    assert raw.startswith("## Dosage")
    assert raw.endswith("Ask a doctor.\n\n")
    assert enhanced == "# Guide\n\n" + raw


@pytest.mark.parametrize("split_levels", [(1, 2, 3, 4), (1,), (2,), (5,), (1, 2, 3, 4, 5, 6), ()])
def test_the_raw_chunks_add_up_to_the_document(split_levels):
    assert "".join(_raw(GUIDE, split_levels=split_levels)) == GUIDE


def test_a_document_with_only_deep_headings_is_kept():
    text = "##### Note\n\nRead this.\n\n###### Detail\n\nAnd this.\n"

    assert _raw(text) == [text]


def test_a_section_above_the_split_levels_gets_its_own_chunk():
    text = "# A\n\nOne.\n\n## B\n\nTwo.\n\n# C\n\nThree.\n"

    assert _raw(text, split_levels=(2,)) == [
        "# A\n\nOne.\n\n",
        "## B\n\nTwo.\n\n",
        "# C\n\nThree.\n",
    ]


def test_leaving_out_the_preamble_keeps_the_deep_sections():
    text = "Preamble.\n\n##### Note\n\nRead this.\n"

    assert _raw(text, include_preamble=False) == ["##### Note\n\nRead this.\n"]
