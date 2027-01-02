import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chunk_lab import (
    bm25_scores,
    chunk,
    compare,
    dedupe_export,
    diff_exports,
    export_records,
    fixed_chunks,
    heading_chunks,
    load_export_records,
    main,
    merge_exports,
    paragraph_chunks,
    query_probe,
    recursive_chunks,
    search_export,
    sentence_chunks,
    stats_export,
    stats_for,
    validate_export,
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
    assert set(rows) == {"fixed", "sentence", "paragraph", "heading", "recursive"}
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


def test_recursive_respects_size_and_keeps_sentences_whole():
    chunks = recursive_chunks(TEXT, size=80)
    assert chunks
    assert all(len(c) <= 80 for c in chunks)
    assert any("Retrieval quality depends on chunking." in c for c in chunks)
    assert chunk(TEXT, "recursive", 80) == chunks


def test_recursive_prefers_line_boundaries_over_sentence_splits():
    # No paragraph break and no sentence punctuation: an oversized block
    # should degrade to line boundaries, keeping each list item intact,
    # where paragraph/sentence packing would fall through to word packing.
    text = "- alpha item one\n- beta item two\n- gamma item three"
    chunks = recursive_chunks(text, size=34)
    assert chunks == ["- alpha item one\n- beta item two", "- gamma item three"]


def test_recursive_hard_splits_a_word_longer_than_size():
    chunks = recursive_chunks("x" * 250, size=100)
    assert [len(c) for c in chunks] == [100, 100, 50]
    assert recursive_chunks("   \n ", size=100) == []


def test_export_records_are_stable_and_embedding_ready():
    records = export_records(TEXT, "sentence", size=80, source="notes.md")
    assert records
    assert [r["index"] for r in records] == list(range(len(records)))
    # Stable ids: re-exporting the same document upserts, never duplicates.
    assert [r["id"] for r in records] == [
        f"notes.md:sentence:{i}" for i in range(len(records))
    ]
    assert export_records(TEXT, "sentence", size=80, source="notes.md") == records
    for r in records:
        assert r["chars"] == len(r["text"]) <= 80
        assert r["est_tokens"] == -(-r["chars"] // 4)
    assert export_records("   ", "fixed", size=80) == []


def test_export_cli_emits_one_json_record_per_line(tmp_path, capsys):
    doc = tmp_path / "doc.txt"
    doc.write_text(TEXT, encoding="utf-8")
    assert main([str(doc), "--size", "80", "--export", "recursive"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    records = [json.loads(line) for line in lines]  # every line is valid JSON
    assert records[0]["id"] == "doc.txt:recursive:0"
    assert all(r["strategy"] == "recursive" and r["text"] for r in records)


def test_bm25_ranks_the_answer_bearing_chunk_first():
    chunks = [
        "Chunking splits a document into pieces for embedding.",
        "Overlap repeats text so boundary answers appear whole.",
        "Vectors are stored in an index and searched at question time.",
    ]
    scores = bm25_scores("why does overlap repeat text at a boundary?", chunks)
    assert scores.index(max(scores)) == 1
    assert scores[1] > scores[0] > 0 or scores[1] > scores[2]


def test_bm25_is_zero_without_overlap_or_chunks():
    assert bm25_scores("quantum tunnelling", ["plain prose here"]) == [0.0]
    assert bm25_scores("", ["anything"]) == [0.0]
    assert bm25_scores("anything", []) == []


def test_query_probe_reports_a_winner_and_margin_per_strategy():
    rows = query_probe(TEXT, "overlap duplication embedding tokens", size=80, overlap=20)
    assert [r["strategy"] for r in rows] == [
        "fixed", "sentence", "paragraph", "heading", "recursive"
    ]
    for r in rows:
        assert r["top_score"] > 0
        assert 0 <= r["top_index"] < r["chunks"]
        assert r["margin"] >= 0
        assert r["top_preview"]


def test_query_cli_prints_probe(tmp_path, capsys):
    doc = tmp_path / "doc.txt"
    doc.write_text(TEXT, encoding="utf-8")
    assert main([str(doc), "--size", "80", "--query", "overlap boundary"]) == 0
    out = capsys.readouterr().out
    assert "recursive" in out and "margin" in out


def test_export_content_hash_detects_only_changed_chunks():
    import hashlib

    before = export_records(TEXT, "paragraph", size=150, source="notes.md")
    for r in before:
        assert r["content_hash"] == hashlib.sha256(r["text"].encode("utf-8")).hexdigest()
    # Editing the second paragraph must leave the first chunk's hash
    # untouched, so a re-export only re-embeds what actually changed.
    edited = TEXT.replace("measure it before you ship", "measure it before you embed")
    after = export_records(edited, "paragraph", size=150, source="notes.md")
    assert [r["id"] for r in after] == [r["id"] for r in before]
    assert after[0]["content_hash"] == before[0]["content_hash"]
    assert after[-1]["content_hash"] != before[-1]["content_hash"]


def _record(record_id, text):
    import hashlib

    return {
        "id": record_id,
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "est_tokens": -(-len(text) // 4),
        "text": text,
    }


def test_diff_exports_plans_minimal_reindex():
    old = [_record("doc:0", "alpha text"), _record("doc:1", "beta text"), _record("doc:2", "gone")]
    new = [_record("doc:0", "alpha text"), _record("doc:1", "beta edited"), _record("doc:3", "fresh")]
    plan = diff_exports(old, new)
    assert [r["id"] for r in plan["upsert"]] == ["doc:1", "doc:3"]  # changed + added
    assert plan["delete"] == ["doc:2"]
    assert plan["unchanged"] == ["doc:0"]
    assert plan["tokens_saved"] == old[0]["est_tokens"] > 0
    assert plan["tokens_to_embed"] == new[1]["est_tokens"] + new[2]["est_tokens"]
    # Identical exports need no work at all.
    same = diff_exports(old, old)
    assert same["upsert"] == same["delete"] == []
    assert same["unchanged"] == ["doc:0", "doc:1", "doc:2"]


def test_load_export_records_rejects_corrupt_input():
    good = json.dumps(_record("doc:0", "alpha"))
    assert load_export_records([good, ""]) == [_record("doc:0", "alpha")]
    with pytest.raises(ValueError, match="invalid JSON"):
        load_export_records(["not json"])
    with pytest.raises(ValueError, match="id and content_hash"):
        load_export_records([json.dumps({"id": "doc:0"})])
    with pytest.raises(ValueError, match="duplicate id"):
        load_export_records([good, good])


def test_diff_export_cli_prints_plan(tmp_path, capsys):
    old_file, new_file = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    old = export_records(TEXT, "paragraph", size=150, source="notes.md")
    edited = TEXT.replace("measure it before you ship", "measure it before you embed")
    new = export_records(edited, "paragraph", size=150, source="notes.md")
    old_file.write_text("\n".join(json.dumps(r) for r in old), encoding="utf-8")
    new_file.write_text("\n".join(json.dumps(r) for r in new), encoding="utf-8")
    assert main([str(new_file), "--diff-export", str(old_file), "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    # Only the edited chunk is re-embedded; the rest is skipped.
    assert [r["id"] for r in plan["upsert"]] == [new[-1]["id"]]
    assert plan["delete"] == []
    assert len(plan["unchanged"]) == len(new) - 1
    assert main([str(new_file), "--diff-export", str(tmp_path / "missing.jsonl")]) == 2


def test_validate_export_catches_stale_hash_and_cost_drift():
    records = export_records(TEXT, "paragraph", size=150, source="notes.md")
    assert validate_export(records) == {
        "records": len(records), "errors": [], "warnings": [], "ok": True,
    }
    # Hand-editing text without updating the hash would make --diff-export
    # skip a changed chunk; the validator must name that record.
    tampered = [dict(r) for r in records]
    tampered[0]["text"] += " Edited after export."
    report = validate_export(tampered)
    assert not report["ok"]
    assert any("content_hash does not match" in e for e in report["errors"])
    assert any("chars=" in e for e in report["errors"])
    # Duplicate text under a new id is a cost warning, not an error.
    dupe = dict(records[0], id="notes.md:paragraph:99")
    report = validate_export(records + [dupe])
    assert report["ok"] and len(report["warnings"]) == 1
    # Empty text can never embed usefully.
    assert not validate_export([dict(records[0], text="  ")])["ok"]


def test_check_export_cli_exit_codes(tmp_path, capsys):
    export_file = tmp_path / "chunks.jsonl"
    records = export_records(TEXT, "recursive", size=150, source="notes.md")
    export_file.write_text(
        "\n".join(json.dumps(r) for r in records), encoding="utf-8"
    )
    assert main([str(export_file), "--check-export"]) == 0
    assert "ok" in capsys.readouterr().out
    records[0]["content_hash"] = "0" * 64
    export_file.write_text(
        "\n".join(json.dumps(r) for r in records), encoding="utf-8"
    )
    assert main([str(export_file), "--check-export", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert main([str(tmp_path / "missing.jsonl"), "--check-export"]) == 2


def test_dedupe_export_keeps_first_copy_and_counts_savings():
    records = export_records(TEXT, "paragraph", size=150, source="notes.md")
    dupe = dict(records[0], id="notes.md:paragraph:99")
    result = dedupe_export(records + [dupe])
    assert [r["id"] for r in result["kept"]] == [r["id"] for r in records]
    assert result["dropped"] == [
        {"id": "notes.md:paragraph:99", "duplicate_of": records[0]["id"]}
    ]
    assert result["tokens_saved"] == dupe["est_tokens"] > 0
    # No duplicates: everything kept, nothing saved.
    clean = dedupe_export(records)
    assert clean["kept"] == records and clean["dropped"] == []
    assert clean["tokens_saved"] == 0
    # Older exports without content_hash still dedupe on the text itself.
    legacy = [dict(r) for r in records]
    for record in legacy:
        del record["content_hash"]
    legacy.append(dict(legacy[1], id="notes.md:paragraph:100"))
    assert dedupe_export(legacy)["dropped"][0]["duplicate_of"] == records[1]["id"]


def test_dedupe_export_cli_emits_jsonl_and_summary(tmp_path, capsys):
    export_file = tmp_path / "chunks.jsonl"
    records = export_records(TEXT, "recursive", size=150, source="notes.md")
    records.append(dict(records[0], id="notes.md:recursive:99"))
    export_file.write_text(
        "\n".join(json.dumps(r) for r in records), encoding="utf-8"
    )
    assert main([str(export_file), "--dedupe-export"]) == 0
    captured = capsys.readouterr()
    kept = [json.loads(line) for line in captured.out.splitlines()]
    assert [r["id"] for r in kept] == [r["id"] for r in records[:-1]]
    assert "1 dropped" in captured.err
    assert main([str(export_file), "--dedupe-export", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["dropped"][0]["id"].endswith(":99")
    assert main([str(tmp_path / "missing.jsonl"), "--dedupe-export"]) == 2


def test_merge_exports_dedupes_identical_and_rejects_conflicts():
    base = export_records(TEXT, "paragraph", size=150, source="a.md")
    other = export_records(TEXT, "paragraph", size=150, source="b.md")
    # Same text, different source ids: everything is added, order preserved.
    result = merge_exports(base, other)
    assert [r["id"] for r in result["merged"]] == [r["id"] for r in base + other]
    assert result["added"] == [r["id"] for r in other]
    assert result["skipped_duplicates"] == []
    assert result["est_tokens"] == sum(r["est_tokens"] for r in base + other)
    # Re-merging an identical export is a no-op, not a duplicate corpus.
    again = merge_exports(base, [dict(r) for r in base])
    assert again["merged"] == base and again["added"] == []
    assert again["skipped_duplicates"] == [r["id"] for r in base]
    # Same id, different text: merging would silently overwrite a vector.
    conflict = [dict(base[0], content_hash="f" * 64)]
    with pytest.raises(ValueError, match="conflicting id"):
        merge_exports(base, conflict)


def test_merge_export_cli_jsonl_summary_and_conflict_exit(tmp_path, capsys):
    base = export_records(TEXT, "recursive", size=150, source="a.md")
    other = export_records(TEXT, "recursive", size=150, source="b.md")
    base_file = tmp_path / "a.jsonl"
    other_file = tmp_path / "b.jsonl"
    base_file.write_text("\n".join(json.dumps(r) for r in base), encoding="utf-8")
    other_file.write_text("\n".join(json.dumps(r) for r in other), encoding="utf-8")
    assert main([str(base_file), "--merge-export", str(other_file)]) == 0
    captured = capsys.readouterr()
    merged = [json.loads(line) for line in captured.out.splitlines()]
    assert [r["id"] for r in merged] == [r["id"] for r in base + other]
    assert "records merged" in captured.err
    # Conflict: exit 2, nothing on stdout to pipe into an embedder.
    other_file.write_text(
        json.dumps(dict(base[0], content_hash="f" * 64)), encoding="utf-8"
    )
    assert main([str(base_file), "--merge-export", str(other_file)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "conflicting id" in captured.err
    assert main([str(base_file), "--merge-export", str(tmp_path / "missing.jsonl")]) == 2


def test_search_export_ranks_matches_and_omits_zero_scores():
    records = export_records(TEXT, "paragraph", size=150, source="a.md")
    records += export_records(
        "Cooking rice needs water, heat and patience.", "paragraph",
        size=150, source="b.md",
    )
    hits = search_export(records, "overlap duplication embedding tokens", top_k=2)
    assert hits and hits[0]["rank"] == 1 and hits[0]["source"] == "a.md"
    assert all(hit["score"] > 0 for hit in hits)
    assert len(hits) <= 2
    # No overlap with the corpus: empty, not padded with non-matches.
    assert search_export(records, "quantum chromodynamics") == []
    with pytest.raises(ValueError, match="top_k"):
        search_export(records, "overlap", top_k=0)
    with pytest.raises(ValueError, match="query"):
        search_export(records, "  ")
    broken = [dict(records[0], text="")]
    with pytest.raises(ValueError, match="text is missing"):
        search_export(broken, "overlap")


def test_search_export_cli_text_json_and_no_match(tmp_path, capsys):
    records = export_records(TEXT, "recursive", size=150, source="a.md")
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    assert main([str(corpus), "--search-export", "overlap boundary", "--top-k", "1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1.") and "a.md:recursive:" in out
    assert main([str(corpus), "--search-export", "overlap", "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert hits and hits[0]["id"].startswith("a.md:recursive:")
    assert main([str(corpus), "--search-export", "zzzqqq"]) == 0
    assert "no chunks" in capsys.readouterr().out
    assert main([str(corpus), "--search-export", "overlap", "--top-k", "0"]) == 2
    assert main([str(tmp_path / "missing.jsonl"), "--search-export", "x"]) == 2


def test_stats_export_breaks_down_corpus_and_duplicate_cost():
    records = export_records(TEXT, "paragraph", size=150, source="a.md")
    records += export_records(TEXT, "recursive", size=150, source="b.md")
    report = stats_export(records)
    assert report["records"] == len(records)
    assert report["est_tokens"] == sum(r["est_tokens"] for r in records)
    assert {row["source"] for row in report["by_source"]} == {"a.md", "b.md"}
    assert {row["strategy"] for row in report["by_strategy"]} == {
        "paragraph", "recursive"
    }
    # Breakdowns must add back up to the totals, not lose records.
    assert sum(r["records"] for r in report["by_source"]) == len(records)
    assert sum(r["est_tokens"] for r in report["by_strategy"]) == report["est_tokens"]
    assert report["min_chars"] <= report["mean_chars"] <= report["max_chars"]
    # Same text under a second source is duplicate text worth flagging.
    assert report["duplicate_records"] > 0 and report["duplicate_tokens"] > 0
    assert stats_export([])["records"] == 0


def test_stats_export_cli_text_json_and_missing(tmp_path, capsys):
    records = export_records(TEXT, "recursive", size=150, source="a.md")
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    assert main([str(corpus), "--stats-export"]) == 0
    out = capsys.readouterr().out
    assert f"{len(records)} records" in out and "source a.md" in out
    assert main([str(corpus), "--stats-export", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["records"] == len(records)
    assert main([str(tmp_path / "missing.jsonl"), "--stats-export"]) == 2
