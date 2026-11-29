from erdic.core.config import Settings
from erdic.ingestion.parsing import Span, chunk_spans, clean, markdown_spans


def test_cleaning_chunking_and_page_boundaries():
    assert clean("The ﬁle is hyphen-\nated.", unwrap=True) == "The file is hyphenated."
    settings = Settings(_env_file=None, chunk_size_tokens=11, chunk_overlap_tokens=4)
    spans = [Span("One short line. " * 5, page=1), Span("z" * 160, page=2)]
    chunks = chunk_spans(spans, settings)
    assert len(chunks) > 3 and all(item["token_count"] <= 11 for item in chunks)
    assert set(item["page_number"] for item in chunks) == {1, 2}
    canonical = "\n\n".join(span.text for span in spans)
    assert all(canonical[item["start_char"]:item["end_char"]] == item["content"] for item in chunks)
    assert "".join(item["content"] for item in chunks if item["page_number"] == 2) == "z" * 160


def test_markdown_provenance_does_not_treat_fences_as_headings():
    source = "# Policy\n\n## Access\n\n```sh\n# Not a heading\n  retain   spaces\n```\n\n## Retention\n\nThirty days."
    first, second = markdown_spans(source)
    assert first.section == "Policy > Access" and "  retain   spaces" in first.text
    assert "# Not a heading" in first.text
    assert second.section == "Policy > Retention" and second.text == "Thirty days."
