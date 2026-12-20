import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chunk_lab import chunk, compare, fixed_chunks, paragraph_chunks, sentence_chunks

TEXT = (
    "Retrieval quality depends on chunking. Small chunks lose context. "
    "Large chunks dilute the match.\n\n"
    "Overlap repeats text so answers near a boundary still appear whole. "
    "That duplication costs embedding tokens, so measure it before you ship."
)


def test_fixed_respects_size_and_overlap():
    chunks = fixed_chunks("abcdefghij", size=4, overlap=1)
    assert chunks == ["abcd", "defg", "ghij", "j"]
    assert all(len(c) <= 4 for c in chunks)


def test_fixed_rejects_bad_overlap():
    with pytest.raises(ValueError):
        fixed_chunks("abc", size=4, overlap=4)


def test_empty_text_gives_no_chunks():
    assert chunk("   \n ", "fixed", 100) == []
    assert chunk("", "sentence", 100) == []
    assert chunk("", "paragraph", 100) == []


def test_sentence_chunks_never_exceed_size_and_keep_sentences_whole():
    chunks = sentence_chunks(TEXT, size=80)
    assert chunks
    assert all(len(c) <= 80 for c in chunks)
    assert "Retrieval quality depends on chunking." in chunks[0]


def test_oversized_sentence_is_hard_split():
    chunks = sentence_chunks("x" * 250, size=100)
    assert [len(c) for c in chunks] == [100, 100, 50]


def test_paragraph_chunks_keep_paragraphs_together_when_they_fit():
    chunks = paragraph_chunks(TEXT, size=500)
    assert len(chunks) == 1
    assert "\n\n" in chunks[0]


def test_compare_reports_all_strategies_and_duplication():
    rows = {r.strategy: r for r in compare(TEXT, size=100, overlap=20)}
    assert set(rows) == {"fixed", "sentence", "paragraph"}
    assert rows["fixed"].duplication_ratio > 1.0  # overlap repeats text
    assert rows["sentence"].duplication_ratio <= 1.0
    assert all(r.chunks >= 1 and r.max_chars <= 100 for r in rows.values())


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        chunk(TEXT, "magic", 100)
