import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chunk_lab import (
    chunk,
    compare,
    fixed_chunks,
    heading_chunks,
    main,
    paragraph_chunks,
    sentence_chunks,
    stats_for,
)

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
    assert set(rows) == {"fixed", "sentence", "paragraph", "heading"}
    assert rows["fixed"].duplication_ratio > 1.0  # overlap repeats text
    assert rows["sentence"].duplication_ratio <= 1.0
    assert all(r.chunks >= 1 and r.max_chars <= 100 for r in rows.values())


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        chunk(TEXT, "magic", 100)


MARKDOWN = (
    "Intro before any heading.\n\n"
    "# Setup\nInstall the package and set your API key.\n\n"
    "## Usage\nRun the command with a file path.\n\n"
    "# Limits\nChunks never exceed the size budget."
)


def test_heading_chunks_keep_headings_with_their_section():
    chunks = heading_chunks(MARKDOWN, size=60)
    assert all(len(c) <= 60 for c in chunks)
    setup = [c for c in chunks if "# Setup" in c]
    assert setup and "Install the package" in setup[0]
    assert any(c.startswith("Intro before") for c in chunks)


def test_heading_chunks_fall_back_to_paragraphs_without_headings():
    assert heading_chunks(TEXT, size=500) == paragraph_chunks(TEXT, size=500)


def test_heading_chunks_split_oversized_section():
    chunks = heading_chunks("# Big\n" + "word " * 100, size=80)
    assert len(chunks) > 1
    assert all(len(c) <= 80 for c in chunks)
    assert chunks[0].startswith("# Big")


def test_stats_estimate_tokens_and_count_tiny_chunks():
    rows = stats_for("fixed", ["x" * 100, "y" * 10], source_chars=110, size=100)
    assert rows.est_tokens == 28  # ceil(110 / 4)
    assert rows.tiny_chunks == 1  # 10 < 25% of 100


def test_stats_empty_chunks_have_no_tiny_or_tokens():
    rows = stats_for("fixed", [], source_chars=0, size=100)
    assert rows.est_tokens == 0
    assert rows.tiny_chunks == 0


def test_show_prints_actual_chunks(tmp_path, capsys):
    doc = tmp_path / "doc.txt"
    doc.write_text(TEXT, encoding="utf-8")
    assert main([str(doc), "--size", "80", "--show", "sentence"]) == 0
    out = capsys.readouterr().out
    assert "--- sentence chunk 1" in out
    assert "Retrieval quality depends on chunking." in out


def test_clean_end_ratio_rewards_sentence_boundaries():
    rows = {r.strategy: r for r in compare(TEXT, size=80, overlap=20)}
    assert rows["sentence"].clean_end_ratio == 1.0
    assert rows["fixed"].clean_end_ratio < 1.0  # window cuts mid-sentence


def test_clean_end_accepts_closing_quote_and_rejects_fragments():
    rows = stats_for("sentence", ['She said "ship it."', "a fragment with no end"], 40, 100)
    assert rows.clean_end_ratio == 0.5
    assert stats_for("fixed", [], source_chars=0, size=100).clean_end_ratio == 0.0
