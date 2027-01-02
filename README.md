# RAG Chunk Lab

Compare text-chunking strategies **before** you embed — with numbers, not vibes.

Chunk size and overlap quietly decide RAG quality: chunks that are too large
dilute retrieval, chunks that are too small lose context, and overlap repeats
text that you pay to embed. This dependency-free Python tool splits a document
five ways and reports the trade-offs.

## Strategies

| Strategy | Behaviour |
|---|---|
| `fixed` | Sliding character window with overlap (the usual baseline) |
| `sentence` | Packs whole sentences up to a character budget |
| `paragraph` | Packs whole paragraphs; splits only oversized ones |
| `heading` | Packs whole Markdown sections, heading kept with its text (falls back to `paragraph` when there are no headings) |
| `recursive` | Tries paragraph, line, sentence, then word boundaries in order, recursing into any piece still over budget — the separator hierarchy most RAG frameworks ship as their default splitter |

## Usage

```bash
python chunk_lab.py examples/sample.txt --size 400 --overlap 80
python chunk_lab.py notes.md --size 800 --json
python chunk_lab.py notes.md --size 400 --show heading  # print the actual chunks
python chunk_lab.py notes.md --size 400 --export recursive > chunks.jsonl
python chunk_lab.py notes.md --size 400 --query "why does overlap cost tokens?"
python chunk_lab.py chunks-v2.jsonl --diff-export chunks-v1.jsonl
python chunk_lab.py chunks.jsonl --check-export   # validate before embedding
python chunk_lab.py chunks.jsonl --dedupe-export > clean.jsonl  # drop duplicate chunks
python chunk_lab.py a.jsonl --merge-export b.jsonl > corpus.jsonl  # merge per-doc exports
python chunk_lab.py corpus.jsonl --search-export "why overlap?" --top-k 3  # search the corpus
python chunk_lab.py corpus.jsonl --stats-export   # what am I about to embed?
```

`--export` emits the winning strategy's chunks as JSONL, one record per
chunk (`id`, `source`, `strategy`, `index`, `chars`, `est_tokens`,
`content_hash`, `text`), ready to hand to an embedder. Ids are stable
(`notes.md:recursive:0`), so re-running the export upserts the same vectors
instead of duplicating them; `content_hash` (SHA-256 of the chunk text) is
the change detector beside the id — a record whose id and hash both match
what is already indexed needs no re-embedding, so editing one paragraph
only re-embeds the chunks that actually changed.

`--diff-export OLD.jsonl` makes that actionable: diff a fresh export
against the previous one and it prints the smallest honest re-index
plan — `upsert` for added/changed chunks, `delete` for ids that
vanished, and a count of unchanged chunks skipped with the embedding
tokens that skipping saves (`--json` for the machine-readable plan).
Corrupt input (bad JSON, missing id/hash, duplicate ids) is rejected
instead of silently producing a wrong plan.

`--check-export` goes one step further and validates that each record
still describes its own text: `content_hash`, `chars` and `est_tokens`
must all match. A hand-edited or truncated export whose hash no longer
matches its text would make `--diff-export` skip a chunk that actually
changed, leaving a stale vector in the index — the check names that
record and exits non-zero, so it can gate an embedding pipeline.
Duplicate text under different ids is reported as a warning (it embeds
fine; it just pays twice for one vector).

`--dedupe-export` acts on that warning: it emits the export with
duplicate-text records dropped (first copy kept, summary on stderr so
stdout stays pipeable JSONL). Boilerplate chunked verbatim into several
chunks otherwise pays full embedding price per copy — and the copies
crowd retrieval, filling top-k slots with the same passage.

`--merge-export OTHER.jsonl` combines per-document exports into one
corpus safely: identical id+hash records are de-duplicated, but the same
id with a different `content_hash` is a hard error — a plain `cat` would
upsert two different chunks into one vector slot and let whichever
embedded last silently win.

`--search-export TEXT` BM25-searches the exported corpus itself — the
exact records, ids included, that an embedder will receive after merging
and deduping — so a question can be sanity-checked against what ships.
Only matching chunks are returned, best first (`--top-k` caps the list);
a query with no match returns nothing rather than a padded list of
zero-score chunks that looks like retrieval working.

`--stats-export` summarises the merged corpus before the embedding bill:
totals, a per-source and per-strategy breakdown (so one document or a
stray strategy cannot quietly dominate the index), the chunk-size
spread, and how many records duplicate earlier text with the tokens
they waste.

Example output:

```text
strategy   chunks   min    mean  median   max    dup  ~tokens  tiny  clean
fixed           6    89   348.2   400.0   400  1.237      523     1    17%
sentence        5   242   336.2     372   374  0.995      421     0   100%
paragraph       7   103   239.9     282   315  0.994      420     0   100%
heading         7   103   239.9     282   315  0.994      420     0   100%
recursive       7   103   239.9     282   315  0.994      420     0   100%
```

`dup` is total chunk characters ÷ source characters. Above `1.0` means overlap
duplication — extra embedding tokens for the same text.

`--query` probes retrieval itself: it BM25-ranks each strategy's chunks
for your question and reports the winning chunk, its score, and the
**margin** over the runner-up. Size statistics say what a strategy costs;
the margin says whether the answer-bearing chunk actually stands out, or
is one paraphrase away from losing to the wrong chunk.

## What to look at

- **mean / median vs max** — a low mean with a high max means uneven chunks;
  retrieval sees very different amounts of context per hit.
- **chunks** — more chunks means more vectors to store and search.
- **dup** — the hidden cost of overlap.
- **~tokens** — rough embedding cost at ~4 chars/token (an estimate, not a
  tokenizer count); overlap shows up here as extra tokens you pay for.
- **tiny** — chunks under 25% of the size budget: hits with thin context.
  `--show <strategy>` prints the actual chunks when a number looks off.
- **clean** — share of chunks ending at a sentence boundary. A fixed window
  can look fine on size while cutting most chunks mid-sentence (17% above);
  the retriever then matches on fragments.

## Tests

```bash
python -m pytest tests/ -q
```

No dependencies beyond the Python 3.10+ standard library (pytest for tests).

## Why I built this

I build RAG apps (see [DocuSense](https://github.com/gauravkr2209/DocuSense)).
Chunking settings were the knob I kept guessing at, so I made the trade-offs
measurable on any document in one command.
