"""RAG Chunk Lab — compare text-chunking strategies before you embed.

Chunk size and overlap quietly decide RAG quality: chunks that are too
large dilute retrieval, chunks that are too small lose context. This
dependency-free tool splits a document five ways and reports the
trade-offs so you can pick settings with evidence, not vibes.

Strategies
----------
fixed     : sliding character window with overlap (the baseline).
sentence  : pack whole sentences up to a character budget.
paragraph : pack whole paragraphs, splitting only oversized ones.
heading   : pack whole Markdown sections, keeping each heading with its text.
recursive : try paragraph, line, sentence, then word boundaries in order,
            recursing into any piece still over budget (the separator
            hierarchy most RAG frameworks ship as their default splitter).

Usage
-----
    python chunk_lab.py examples/sample.txt --size 400 --overlap 80
    python chunk_lab.py notes.md --size 800 --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_PARAGRAPH_RE = re.compile(r"\n\s*\n")
_HEADING_RE = re.compile(r"^(#{1,6})\s+\S", re.MULTILINE)


@dataclass
class ChunkStats:
    strategy: str
    chunks: int
    min_chars: int
    max_chars: int
    mean_chars: float
    median_chars: float
    total_chars: int  # includes overlap duplication
    duplication_ratio: float  # total_chars / source_chars
    est_tokens: int  # rough embedding cost: ceil(total_chars / 4)
    tiny_chunks: int  # chunks under 25% of the size budget (thin context)
    clean_end_ratio: float  # share of chunks ending at a sentence boundary


def _validate(size: int, overlap: int) -> None:
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than size")


def fixed_chunks(text: str, size: int, overlap: int = 0) -> list[str]:
    """Sliding character window; every chunk except the last is `size` long."""
    _validate(size, overlap)
    text = text.strip()
    if not text:
        return []
    step = size - overlap
    return [text[i : i + size] for i in range(0, len(text), step) if text[i : i + size].strip()]


def _pack(units: list[str], size: int, joiner: str) -> list[str]:
    """Greedily pack units into chunks of at most `size` characters."""
    chunks: list[str] = []
    current = ""
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        if len(unit) > size:  # oversized unit: flush, then split it by sentence
            if current:
                chunks.append(current)
                current = ""
            sentences = [s for s in _SENTENCE_RE.split(unit) if s.strip()]
            if len(sentences) > 1:
                chunks.extend(_pack(sentences, size, joiner=" "))
            else:
                chunks.extend(fixed_chunks(unit, size, overlap=0))
            continue
        candidate = f"{current}{joiner}{unit}" if current else unit
        if len(candidate) <= size:
            current = candidate
        else:
            chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return chunks


def sentence_chunks(text: str, size: int) -> list[str]:
    """Pack whole sentences; never cut a sentence unless it exceeds `size`."""
    _validate(size, 0)
    sentences = [s for s in _SENTENCE_RE.split(text.strip()) if s.strip()]
    return _pack(sentences, size, joiner=" ")


def paragraph_chunks(text: str, size: int) -> list[str]:
    """Pack whole paragraphs; split only paragraphs longer than `size`."""
    _validate(size, 0)
    paragraphs = [p for p in _PARAGRAPH_RE.split(text.strip()) if p.strip()]
    return _pack(paragraphs, size, joiner="\n\n")


def heading_chunks(text: str, size: int) -> list[str]:
    """Pack whole Markdown sections; a heading stays with the text under it.

    Text before the first heading is its own section. A section longer than
    `size` is split by paragraph/sentence (only the first piece keeps the
    heading). With no headings at all this falls back to paragraph packing,
    so plain-text files still get a sensible result.
    """
    _validate(size, 0)
    text = text.strip()
    if not text:
        return []
    starts = [m.start() for m in _HEADING_RE.finditer(text)]
    if not starts:
        return paragraph_chunks(text, size)
    bounds = ([0] if starts[0] > 0 else []) + starts + [len(text)]
    sections = [text[bounds[i] : bounds[i + 1]].strip() for i in range(len(bounds) - 1)]
    return _pack([s for s in sections if s], size, joiner="\n\n")


# Coarsest boundary first. Sentence separators keep the punctuation with
# the sentence it ends; the empty separator is the hard split of last resort.
_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", " ", "")


def _split_on(text: str, separator: str) -> list[str]:
    if separator in (". ", "? ", "! "):
        parts = text.split(separator)
        return [p + separator[0] for p in parts[:-1]] + parts[-1:]
    return text.split(separator)


def _recursive(text: str, size: int, separators: tuple[str, ...]) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    separator, rest = separators[0], separators[1:]
    if separator == "":
        return fixed_chunks(text, size, overlap=0)
    if separator not in text:
        return _recursive(text, size, rest)
    joiner = separator if separator in ("\n\n", "\n") else " "
    chunks: list[str] = []
    current = ""
    for piece in _split_on(text, separator):
        piece = piece.strip()
        if not piece:
            continue
        if len(piece) > size:  # still oversized: try the next boundary down
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_recursive(piece, size, rest))
            continue
        candidate = f"{current}{joiner}{piece}" if current else piece
        if len(candidate) <= size:
            current = candidate
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def recursive_chunks(text: str, size: int) -> list[str]:
    """Split on the coarsest boundary that fits, recursing when it does not.

    Paragraph breaks are preferred, then line breaks, sentence ends and
    finally spaces; a single word longer than `size` is hard-split. Unlike
    `paragraph`, an oversized paragraph degrades one boundary at a time
    instead of jumping straight to sentences, so list items and line-broken
    text keep their structure.
    """
    _validate(size, 0)
    return _recursive(text, size, _SEPARATORS)


STRATEGIES = ("fixed", "sentence", "paragraph", "heading", "recursive")


def chunk(text: str, strategy: str, size: int, overlap: int = 0) -> list[str]:
    if strategy == "fixed":
        return fixed_chunks(text, size, overlap)
    if strategy == "sentence":
        return sentence_chunks(text, size)
    if strategy == "paragraph":
        return paragraph_chunks(text, size)
    if strategy == "heading":
        return heading_chunks(text, size)
    if strategy == "recursive":
        return recursive_chunks(text, size)
    raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")


_CLEAN_END_RE = re.compile(r"""[.!?…]["'’”)]*$""")


def _ends_clean(chunk_text: str) -> bool:
    """True when a chunk ends at a sentence boundary, not mid-sentence.

    Terminal punctuation counts, optionally followed by a closing quote
    or bracket (``...she said."``). A chunk cut mid-word or mid-sentence
    forces the retriever to match on a fragment, so this is the boundary
    quality the size numbers alone do not show.
    """
    return bool(_CLEAN_END_RE.search(chunk_text.strip()))


def stats_for(
    strategy: str, chunks: list[str], source_chars: int, size: int = 400
) -> ChunkStats:
    lengths = [len(c) for c in chunks] or [0]
    total = sum(lengths)
    return ChunkStats(
        strategy=strategy,
        chunks=len(chunks),
        min_chars=min(lengths),
        max_chars=max(lengths),
        mean_chars=round(statistics.fmean(lengths), 1),
        median_chars=round(statistics.median(lengths), 1),
        total_chars=total,
        duplication_ratio=round(total / source_chars, 3) if source_chars else 0.0,
        # ~4 chars/token is the usual English rule of thumb; label it an
        # estimate everywhere it is shown, never a tokenizer count.
        est_tokens=-(-total // 4),
        tiny_chunks=sum(1 for n in lengths if chunks and n < size / 4),
        clean_end_ratio=(
            round(sum(1 for c in chunks if _ends_clean(c)) / len(chunks), 3)
            if chunks
            else 0.0
        ),
    )


def export_records(
    text: str,
    strategy: str,
    size: int = 400,
    overlap: int = 0,
    source: str = "document",
) -> list[dict]:
    """Chunks as embedding-ready records, one dict per chunk.

    Comparing strategies is only half the job: once a strategy wins, its
    chunks still have to reach an embedder. Each record carries a stable
    id (``source:strategy:index``) so re-running the export upserts the
    same vectors instead of duplicating them, plus the char/token size
    so a pipeline can budget before it pays to embed. ``content_hash``
    (SHA-256 of the chunk text) is the change detector beside the stable
    id: on re-export, a record whose id and hash both match what is
    already indexed needs no re-embedding, so editing one paragraph of
    a document only re-embeds the chunks that actually changed.
    """
    return [
        {
            "id": f"{source}:{strategy}:{i}",
            "source": source,
            "strategy": strategy,
            "index": i,
            "chars": len(piece),
            "est_tokens": -(-len(piece) // 4),
            "content_hash": hashlib.sha256(piece.encode("utf-8")).hexdigest(),
            "text": piece,
        }
        for i, piece in enumerate(chunk(text, strategy, size, overlap))
    ]


_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def bm25_scores(query: str, chunks: list[str]) -> list[float]:
    """BM25 score of every chunk for ``query`` (higher retrieves first).

    Size statistics say what a strategy costs; they do not say whether
    the chunk holding the answer actually wins retrieval. BM25 is the
    classic keyword baseline a hybrid RAG stack still runs beside
    vectors, so scoring each strategy's chunks with it is a cheap,
    dependency-free probe: if the answer-bearing chunk does not rank
    first here, the chunking -- not the embedder -- is the first suspect.
    """
    query_terms = _tokens(query)
    if not query_terms or not chunks:
        return [0.0] * len(chunks)
    docs = [_tokens(c) for c in chunks]
    avg_len = sum(len(d) for d in docs) / len(docs) or 1.0
    k1, b = 1.5, 0.75
    scores = []
    for doc in docs:
        score = 0.0
        for term in set(query_terms):
            tf = doc.count(term)
            if not tf:
                continue
            df = sum(1 for d in docs if term in d)
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1 - b + b * len(doc) / avg_len)
            score += idf * tf * (k1 + 1) / denom
        scores.append(round(score, 4))
    return scores


def query_probe(text: str, query: str, size: int = 400, overlap: int = 80) -> list[dict]:
    """Per strategy: does the best chunk for ``query`` stand out?

    ``margin`` is top score minus runner-up: a strategy whose winner
    barely beats the rest is one paraphrase away from retrieving the
    wrong chunk, however tidy its size statistics look.
    """
    # A small --size with the default overlap should still probe, not error.
    overlap = min(overlap, size - 1) if size > 1 else 0
    rows = []
    for strategy in STRATEGIES:
        chunks = chunk(text, strategy, size, overlap if strategy == "fixed" else 0)
        scores = bm25_scores(query, chunks)
        ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
        top = ranked[0] if ranked else None
        runner_up = scores[ranked[1]] if len(ranked) > 1 else 0.0
        rows.append({
            "strategy": strategy,
            "chunks": len(chunks),
            "top_index": top,
            "top_score": scores[top] if top is not None else 0.0,
            "margin": round((scores[top] - runner_up) if top is not None else 0.0, 4),
            "top_preview": " ".join(chunks[top].split())[:100] if top is not None else "",
        })
    return rows



def load_export_records(lines) -> list[dict]:
    """Parse `--export` JSONL back into records, rejecting corrupt input.

    A diff is only trustworthy if both sides are well-formed: every line
    must be a JSON object with a unique ``id`` and a ``content_hash``.
    Duplicate ids would make upsert/delete ambiguous, so they are an
    error rather than a silent last-one-wins.
    """
    records, seen = [], set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {number}: invalid JSON ({exc.msg})") from exc
        if not isinstance(record, dict) or not record.get("id") or not record.get("content_hash"):
            raise ValueError(f"line {number}: record needs an id and content_hash")
        if record["id"] in seen:
            raise ValueError(f"line {number}: duplicate id {record['id']!r}")
        seen.add(record["id"])
        records.append(record)
    return records


def diff_exports(old: list[dict], new: list[dict]) -> dict:
    """Plan a re-index from two exports: upsert, delete, or skip each chunk.

    Stable ids say *which* vector a chunk owns; ``content_hash`` says
    whether its text changed. Together they turn a full re-embed into
    the smallest honest update: added and changed records are upserted,
    ids that vanished are deleted, and unchanged records are skipped --
    ``tokens_saved`` is the embedding cost that skipping avoids. A chunk
    that merely moved index gets a new id, so it shows as delete+upsert;
    that is correct, because the vector it replaces lives under the old id.
    """
    old_by_id = {r["id"]: r for r in old}
    new_by_id = {r["id"]: r for r in new}
    upsert = [
        r for r in new
        if r["id"] not in old_by_id or old_by_id[r["id"]]["content_hash"] != r["content_hash"]
    ]
    unchanged = [
        r["id"] for r in new
        if r["id"] in old_by_id and old_by_id[r["id"]]["content_hash"] == r["content_hash"]
    ]
    return {
        "upsert": upsert,
        "delete": [r["id"] for r in old if r["id"] not in new_by_id],
        "unchanged": unchanged,
        "tokens_to_embed": sum(r.get("est_tokens", 0) for r in upsert),
        "tokens_saved": sum(
            new_by_id[i].get("est_tokens", 0) for i in unchanged
        ),
    }


def validate_export(records: list[dict]) -> dict:
    """Check an export is internally consistent before it reaches an embedder.

    ``load_export_records`` proves the file parses; this proves the records
    still describe their own text. A ``content_hash`` that no longer matches
    ``text`` (hand-edited JSONL, a truncated copy, a merge gone wrong) would
    make ``--diff-export`` skip a chunk that actually changed, silently
    leaving a stale vector in the index. ``chars``/``est_tokens`` drift is
    the same class of lie about cost. Duplicate text under different ids is
    only a warning: it embeds fine, it just pays twice for one vector.
    """
    errors: list[str] = []
    warnings: list[str] = []
    seen_hashes: dict[str, str] = {}
    for record in records:
        rid = record.get("id", "<missing id>")
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{rid}: text is missing or empty")
            continue
        actual_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if record.get("content_hash") != actual_hash:
            errors.append(f"{rid}: content_hash does not match text")
        if "chars" in record and record["chars"] != len(text):
            errors.append(f"{rid}: chars={record['chars']} but text is {len(text)} chars")
        if "est_tokens" in record and record["est_tokens"] != -(-len(text) // 4):
            errors.append(f"{rid}: est_tokens={record['est_tokens']} does not match text length")
        if actual_hash in seen_hashes:
            warnings.append(
                f"{rid}: same text as {seen_hashes[actual_hash]} — duplicate embedding cost"
            )
        else:
            seen_hashes[actual_hash] = rid
    return {"records": len(records), "errors": errors, "warnings": warnings,
            "ok": not errors}


def dedupe_export(records: list[dict]) -> dict:
    """Drop records whose text duplicates an earlier record, keeping the first.

    ``--check-export`` only warns about duplicate text; this acts on it.
    Boilerplate (headers, footers, repeated disclaimers) chunked from a
    long document often lands in several chunks verbatim, and embedding
    each copy pays full price for a vector the index already has — worse,
    the copies crowd retrieval, so one boilerplate passage can fill every
    top-k slot. Identity is the ``content_hash`` when present (it is the
    hash of the exact text), falling back to hashing ``text`` itself, so
    records from an older export without hashes still dedupe. The first
    occurrence wins because its id is the one earlier diffs already know.
    """
    kept: list[dict] = []
    dropped: list[dict] = []
    seen: dict[str, str] = {}
    tokens_saved = 0
    for record in records:
        key = record.get("content_hash") or hashlib.sha256(
            str(record.get("text", "")).encode("utf-8")
        ).hexdigest()
        if key in seen:
            dropped.append({"id": record.get("id"), "duplicate_of": seen[key]})
            tokens_saved += record.get("est_tokens", 0)
        else:
            seen[key] = record.get("id")
            kept.append(record)
    return {"kept": kept, "dropped": dropped, "tokens_saved": tokens_saved}


def merge_exports(base: list[dict], other: list[dict]) -> dict:
    """Merge two exports into one corpus without silently overwriting vectors.

    Per-document exports have to become one index eventually. A plain
    ``cat a.jsonl b.jsonl`` is unsafe: the same ``id`` in both files with
    different text would upsert two different chunks into one vector slot,
    and whichever embedded last would win with no trace. So identical
    id+hash pairs are de-duplicated (re-exporting a shared document is
    harmless), while the same id with a different ``content_hash`` is a
    hard error naming the id — rename a source or re-export, do not guess.
    Order is base first, then the new records from ``other`` in file order,
    so merged output stays diff-stable against either input.
    """
    merged = list(base)
    by_id = {r["id"]: r for r in base}
    added: list[str] = []
    skipped: list[str] = []
    for record in other:
        existing = by_id.get(record["id"])
        if existing is None:
            by_id[record["id"]] = record
            merged.append(record)
            added.append(record["id"])
        elif existing.get("content_hash") == record.get("content_hash"):
            skipped.append(record["id"])
        else:
            raise ValueError(
                f"conflicting id {record['id']!r}: same id, different "
                "content_hash — merging would silently overwrite a vector"
            )
    return {
        "merged": merged,
        "added": added,
        "skipped_duplicates": skipped,
        "est_tokens": sum(r.get("est_tokens", 0) for r in merged),
    }


def search_export(records: list[dict], query: str, top_k: int = 5) -> list[dict]:
    """BM25-search an exported corpus, returning only chunks that match.

    ``--query`` probes one document before chunking choices are locked in;
    this searches the corpus that actually ships -- after merging and
    deduping -- so a question can be sanity-checked against the exact
    records an embedder will receive, ids included. Zero-score records are
    omitted rather than padded into the results: a top-k list full of
    non-matches looks like retrieval working when it is not. Ties keep
    export order, so results are stable across runs.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not query.strip():
        raise ValueError("query must not be empty")
    for record in records:
        if not isinstance(record.get("text"), str) or not record["text"].strip():
            raise ValueError(f"{record.get('id', '<missing id>')}: text is missing or empty")
    scores = bm25_scores(query, [r["text"] for r in records])
    ranked = sorted(
        (i for i, score in enumerate(scores) if score > 0),
        key=lambda i: (-scores[i], i),
    )[:top_k]
    return [
        {
            "rank": rank,
            "id": records[i]["id"],
            "source": records[i].get("source"),
            "strategy": records[i].get("strategy"),
            "score": round(scores[i], 4),
            "preview": " ".join(records[i]["text"].split())[:100],
        }
        for rank, i in enumerate(ranked, 1)
    ]


def stats_export(records: list[dict]) -> dict:
    """Summarise an exported corpus before paying to embed it.

    The other export modes each answer one question (is it valid, what
    changed, what matches); none answers "what am I about to embed?"
    after several per-document exports are merged. A corpus can quietly
    be dominated by one source, mix strategies that were never meant to
    ship together, or carry duplicate text that ``--dedupe-export``
    would drop. This reports totals plus a per-source and per-strategy
    breakdown (records, chars, ~tokens), the chunk-size spread, and how
    many records duplicate earlier text with the tokens they waste --
    so the embed bill and the skew are visible before the API call,
    not on the invoice. Missing source/strategy group under ``None``
    rather than being dropped, so old exports still summarise honestly.
    """
    def group(key: str) -> list[dict]:
        buckets: dict = {}
        for record in records:
            bucket = buckets.setdefault(
                record.get(key), {"records": 0, "chars": 0, "est_tokens": 0}
            )
            bucket["records"] += 1
            bucket["chars"] += record.get("chars", len(str(record.get("text", ""))))
            bucket["est_tokens"] += record.get("est_tokens", 0)
        return [
            {key: name, **bucket}
            for name, bucket in sorted(
                buckets.items(), key=lambda item: (-item[1]["est_tokens"], str(item[0]))
            )
        ]

    sizes = [r.get("chars", len(str(r.get("text", "")))) for r in records]
    deduped = dedupe_export(records)
    return {
        "records": len(records),
        "chars": sum(sizes),
        "est_tokens": sum(r.get("est_tokens", 0) for r in records),
        "min_chars": min(sizes, default=0),
        "max_chars": max(sizes, default=0),
        "mean_chars": round(sum(sizes) / len(sizes), 1) if sizes else 0,
        "duplicate_records": len(deduped["dropped"]),
        "duplicate_tokens": deduped["tokens_saved"],
        "by_source": group("source"),
        "by_strategy": group("strategy"),
    }


def compare(text: str, size: int = 400, overlap: int = 80) -> list[ChunkStats]:
    source_chars = len(text.strip())
    return [
        stats_for(s, chunk(text, s, size, overlap), source_chars, size)
        for s in STRATEGIES
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", help="UTF-8 text/Markdown file to chunk")
    parser.add_argument("--size", type=int, default=400, help="max chunk chars (default 400)")
    parser.add_argument("--overlap", type=int, default=80, help="fixed-strategy overlap (default 80)")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    parser.add_argument(
        "--top-k", type=int, default=5, help="max hits for --search-export (default 5)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--show",
        choices=STRATEGIES,
        help="print the actual chunks for one strategy instead of the table",
    )
    mode.add_argument(
        "--query",
        metavar="TEXT",
        help="probe retrieval: BM25-rank each strategy's chunks for this query",
    )
    mode.add_argument(
        "--export",
        choices=STRATEGIES,
        help="emit one strategy's chunks as JSONL records ready to embed",
    )
    mode.add_argument(
        "--check-export",
        action="store_true",
        help="validate this export file: hash/chars/est_tokens must match "
        "each record's text (exit 1 if not)",
    )
    mode.add_argument(
        "--dedupe-export",
        action="store_true",
        help="emit this export with duplicate-text records dropped "
        "(first copy kept; summary on stderr, JSONL on stdout)",
    )
    mode.add_argument(
        "--merge-export",
        metavar="OTHER.jsonl",
        help="merge this export with another into one corpus JSONL "
        "(identical id+hash de-duplicated; same id, different hash is "
        "an error; summary on stderr)",
    )
    mode.add_argument(
        "--search-export",
        metavar="TEXT",
        help="BM25-search this export corpus for TEXT (only matching "
        "chunks, best first; --top-k caps the hits)",
    )
    mode.add_argument(
        "--stats-export",
        action="store_true",
        help="summarise this export corpus: totals, per-source/strategy "
        "breakdown and duplicate-text cost before embedding",
    )
    mode.add_argument(
        "--diff-export",
        metavar="OLD.jsonl",
        help="diff this export file against an older export: print the "
        "upsert/delete/skip plan instead of re-embedding everything",
    )
    args = parser.parse_args(argv)

    if args.check_export:
        try:
            records = load_export_records(
                Path(args.file).read_text(encoding="utf-8").splitlines()
            )
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        report = validate_export(records)
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            for problem in report["errors"]:
                print(f"error   {problem}")
            for problem in report["warnings"]:
                print(f"warning {problem}")
            verdict = "ok" if report["ok"] else "FAILED"
            print(
                f"\n{report['records']} records checked: {verdict} "
                f"({len(report['errors'])} errors, {len(report['warnings'])} warnings)."
            )
        return 0 if report["ok"] else 1

    if args.dedupe_export:
        try:
            records = load_export_records(
                Path(args.file).read_text(encoding="utf-8").splitlines()
            )
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        result = dedupe_export(records)
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            for record in result["kept"]:
                print(json.dumps(record, ensure_ascii=False))
            for drop in result["dropped"]:
                print(
                    f"dropped {drop['id']} (duplicate of {drop['duplicate_of']})",
                    file=sys.stderr,
                )
            print(
                f"{len(result['kept'])} kept, {len(result['dropped'])} dropped "
                f"(~{result['tokens_saved']} tokens saved).",
                file=sys.stderr,
            )
        return 0

    if args.merge_export:
        try:
            base = load_export_records(
                Path(args.file).read_text(encoding="utf-8").splitlines()
            )
            other = load_export_records(
                Path(args.merge_export).read_text(encoding="utf-8").splitlines()
            )
            result = merge_exports(base, other)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            for record in result["merged"]:
                print(json.dumps(record, ensure_ascii=False))
            print(
                f"{len(result['merged'])} records merged "
                f"({len(result['added'])} added, "
                f"{len(result['skipped_duplicates'])} identical duplicates "
                f"skipped, ~{result['est_tokens']} tokens to embed).",
                file=sys.stderr,
            )
        return 0

    if args.search_export:
        try:
            records = load_export_records(
                Path(args.file).read_text(encoding="utf-8").splitlines()
            )
            hits = search_export(records, args.search_export, top_k=args.top_k)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(hits, indent=2, ensure_ascii=False))
        elif not hits:
            print(f"no chunks in {args.file} match {args.search_export!r}.")
        else:
            for hit in hits:
                print(
                    f"{hit['rank']}. {hit['score']:.3f}  {hit['id']}  {hit['preview']}"
                )
        return 0

    if args.stats_export:
        try:
            records = load_export_records(
                Path(args.file).read_text(encoding="utf-8").splitlines()
            )
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        report = stats_export(records)
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(
                f"{report['records']} records, {report['chars']} chars, "
                f"~{report['est_tokens']} tokens to embed "
                f"(chunk chars min {report['min_chars']}, "
                f"mean {report['mean_chars']}, max {report['max_chars']})."
            )
            for label, rows in (("source", report["by_source"]),
                                ("strategy", report["by_strategy"])):
                for row in rows:
                    print(
                        f"  {label} {row[label]}: {row['records']} records, "
                        f"~{row['est_tokens']} tokens"
                    )
            if report["duplicate_records"]:
                print(
                    f"warning: {report['duplicate_records']} records duplicate "
                    f"earlier text (~{report['duplicate_tokens']} tokens) -- "
                    "run --dedupe-export before embedding."
                )
        return 0

    if args.diff_export:
        try:
            new = load_export_records(Path(args.file).read_text(encoding="utf-8").splitlines())
            old = load_export_records(
                Path(args.diff_export).read_text(encoding="utf-8").splitlines()
            )
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        plan = diff_exports(old, new)
        if args.json:
            print(json.dumps(plan, indent=2, ensure_ascii=False))
        else:
            for record in plan["upsert"]:
                print(f"upsert    {record['id']}")
            for record_id in plan["delete"]:
                print(f"delete    {record_id}")
            print(
                f"\n{len(plan['upsert'])} to embed (~{plan['tokens_to_embed']} tokens), "
                f"{len(plan['delete'])} to delete, "
                f"{len(plan['unchanged'])} unchanged "
                f"(~{plan['tokens_saved']} tokens saved by skipping them)."
            )
        return 0

    text = Path(args.file).read_text(encoding="utf-8")
    if not text.strip():
        print("error: file is empty", file=sys.stderr)
        return 2
    try:
        if args.show:
            # Overlap only applies to `fixed`; don't let the default overlap
            # reject a small --size for the other strategies.
            overlap = args.overlap if args.show == "fixed" else 0
            for i, piece in enumerate(chunk(text, args.show, args.size, overlap), 1):
                print(f"--- {args.show} chunk {i} ({len(piece)} chars) ---")
                print(piece)
            return 0
        if args.query:
            rows = query_probe(text, args.query, args.size, args.overlap)
            if args.json:
                print(json.dumps(rows, indent=2))
            else:
                for r in rows:
                    print(
                        f"{r['strategy']:<10} top chunk {r['top_index']} "
                        f"score {r['top_score']:.3f} margin {r['margin']:.3f}  "
                        f"{r['top_preview']}"
                    )
                print(
                    "\nmargin = top BM25 score minus runner-up; a thin margin "
                    "means retrieval is fragile for this query."
                )
            return 0
        if args.export:
            overlap = args.overlap if args.export == "fixed" else 0
            for record in export_records(
                text, args.export, args.size, overlap, source=Path(args.file).name
            ):
                print(json.dumps(record, ensure_ascii=False))
            return 0
        rows = compare(text, size=args.size, overlap=args.overlap)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps([asdict(r) for r in rows], indent=2))
    else:
        print(
            f"{'strategy':<10} {'chunks':>6} {'min':>5} {'mean':>7} {'median':>7} "
            f"{'max':>5} {'dup':>6} {'~tokens':>8} {'tiny':>5} {'clean':>6}"
        )
        for r in rows:
            print(
                f"{r.strategy:<10} {r.chunks:>6} {r.min_chars:>5} {r.mean_chars:>7} "
                f"{r.median_chars:>7} {r.max_chars:>5} {r.duplication_ratio:>6} "
                f"{r.est_tokens:>8} {r.tiny_chunks:>5} {r.clean_end_ratio:>6.0%}"
            )
        print(
            "\ndup = total chunk chars / source chars (>1 means overlap duplication)."
            "\n~tokens = rough embedding cost at ~4 chars/token (estimate, not a tokenizer)."
            "\ntiny = chunks under 25% of the size budget — thin context per hit."
            "\nclean = share of chunks ending at a sentence boundary (not mid-sentence)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
