# life_chat — Architecture & Documentation

Drop WhatsApp exports into `chats/` and talk to the people in them. The app indexes every message locally, retrieves similar moments with BM25, and asks a cheap LLM (via OpenRouter or xAI) to reply in that person's voice — or as the whole group.

**Version:** 0.1.0  
**Python:** ≥ 3.12  
**Package manager:** `uv`

---

## Table of contents

1. [Overview](#1-overview)
2. [High-level architecture](#2-high-level-architecture)
3. [Repository layout](#3-repository-layout)
4. [Module reference](#4-module-reference)
5. [Data model](#5-data-model)
6. [Ingestion pipeline](#6-ingestion-pipeline)
7. [RAG retrieval](#7-rag-retrieval)
8. [Generation](#8-generation)
9. [User interfaces](#9-user-interfaces)
10. [Configuration](#10-configuration)
11. [Setup & run](#11-setup--run)
12. [Testing](#12-testing)
13. [Privacy & data flow](#13-privacy--data-flow)
14. [Extending the app](#14-extending-the-app)

---

## 1. Overview

**life_chat** is a local RAG (retrieval-augmented generation) desktop/CLI app that:

1. Reads WhatsApp `.zip` or `.txt` exports from `chats/`.
2. Parses Android and iOS transcripts (multiline bubbles, system lines, media placeholders).
3. Builds a per-chat BM25 index of conversation windows and reply exemplars.
4. On each user message, retrieves the closest history and prompts an LLM to produce 1–3 short WhatsApp-style bubbles as a chosen persona (or as multiple group members).

Chats stay on disk. Only the small retrieved snippets plus the live session history are sent to the LLM API.

---

## 2. High-level architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  chats/     │────▶│   ingest     │────▶│  data/index/    │
│  .zip/.txt  │     │  parse +     │     │  meta.json      │
└─────────────┘     │  profiles    │     │  <chat_id>.json │
                    └──────────────┘     └────────┬────────┘
                                                  │
                    ┌──────────────┐              │
                    │   Engine     │◀─────────────┘
                    │  (pipeline)  │
                    └──────┬───────┘
           ┌───────────────┼───────────────┐
           ▼               ▼               ▼
    ┌────────────┐  ┌────────────┐  ┌────────────┐
    │ ChatIndex  │  │  generate  │  │  UI / CLI  │
    │ BM25 search│─▶│  OpenRouter│◀─│  CustomTk  │
    └────────────┘  │  / xAI     │  └────────────┘
                    └────────────┘
```

### Request path (one reply)

1. User types a message in the GUI or CLI.
2. `Engine.reply()` appends it to the last `LIVE_HISTORY` (6) live messages.
3. Live history is formatted as `Sender: text` lines and passed to `ChatIndex.search()`.
4. BM25 ranks conversation windows and reply exemplars; persona and recency boosts apply.
5. Top `RETRIEVE_K` (6) hits plus style profiles go into a system/user prompt.
6. The LLM returns JSON bubbles; the app parses and displays them as incoming messages.

### Index path

1. Fingerprint of `chats/` (file names, sizes, mtimes) + `INDEX_VERSION` is compared to `data/index/meta.json`.
2. On cache hit, JSON indexes load from disk.
3. On miss or **Rebuild index** / `--force`, exports are parsed, profiles built, and JSON rewritten.

---

## 3. Repository layout

```
life_chat/                 # project root
├── main.py                # thin entry: uv run python main.py → GUI
├── pyproject.toml         # package metadata & dependencies
├── .env / .env.example    # API keys and identity
├── chats/                 # WhatsApp exports (.zip or .txt)
├── data/
│   └── index/             # cached per-chat JSON + meta.json
├── life_chat/             # Python package
│   ├── __init__.py
│   ├── __main__.py        # CLI: ingest | search | chat | gui
│   ├── config.py          # paths, RAG knobs, LLM provider helpers
│   ├── parse.py           # WhatsApp transcript → Message list
│   ├── ingest.py          # export discovery, profiles, index I/O
│   ├── retrieve.py        # BM25 ChatIndex, Chunk/Hit
│   ├── generate.py        # prompts + OpenAI-compatible client
│   ├── pipeline.py        # Engine facade (load + reply)
│   └── ui.py              # CustomTkinter desktop app
└── tests/
    ├── fixtures/          # sample_direct.txt, sample_group.txt
    ├── test_parse.py
    ├── test_pipeline.py
    ├── test_generate.py
    └── test_real_exports.py
```

---

## 4. Module reference

| Module | Responsibility |
|--------|----------------|
| `config.py` | Root paths (`CHATS_DIR`, `INDEX_DIR`), RAG constants, `.env` loading, API key / base URL / model resolution |
| `parse.py` | Android/iOS line regexes; `Message` dataclass; system/media/deleted classification; titles and chat IDs |
| `ingest.py` | Zip/txt discovery; `you` detection; direct vs group; `StyleProfile`; fingerprint cache; JSON save/load |
| `retrieve.py` | Window + reply chunking; BM25Okapi; persona/recency scoring; `GROUP_PERSONA` |
| `generate.py` | OpenAI client; person vs group prompts; JSON completion with fallbacks; reply parsing |
| `pipeline.py` | `Engine` + `load_engine()` — ties ingest, retrieve, generate for UI/CLI |
| `ui.py` | WhatsApp-like dark CustomTkinter UI; background indexing and reply threads |
| `__main__.py` | Argparse CLI and default `gui` command |

### Dependencies

| Package | Use |
|---------|-----|
| `customtkinter` | Desktop UI |
| `openai` | OpenAI-compatible chat completions (OpenRouter / xAI) |
| `python-dotenv` | Load `.env` |
| `rank-bm25` | Sparse retrieval |
| `pytest` (dev) | Tests |

---

## 5. Data model

### `Message` (`parse.py`)

| Field | Type | Notes |
|-------|------|--------|
| `timestamp` | `str` | ISO-ish (`YYYY-MM-DDTHH:MM`) when parse succeeds |
| `sender` | `str` | Empty for system lines |
| `text` | `str` | Body or media placeholder like `[sent a photo]` |
| `kind` | `str` | `text` \| `media` \| `deleted` \| `system` |
| `session_id` | `int` | Consecutive messages closer than `SESSION_GAP_HOURS` (4). `-1` on old JSON that has no session yet |

System messages are dropped before indexing (`usable = kind != system`).

### `StyleProfile` (`ingest.py`)

Per-person stats used in prompts:

- `n_messages`, `median_chars`, `mean_chars`, `p95_chars`, `p99_chars`
- `emoji_rate`, `mean_burst`, `p95_burst`, `short_rate`
- `lowercase_ratio`, `ends_with_period_rate`, `ellipsis_rate`, `question_rate`
- `script_ratio` — share of letters that are Latin, Tamil, or another script
- `top_emoji` (10), `top_openers`, `top_closers`, `top_phrases` (word 2-grams and 3-grams)
- `markers` — frequent non-stopword tokens (Tanglish/slang cues)

### `IndexedChat` (`ingest.py`)

| Field | Meaning |
|-------|---------|
| `chat_id` | Slug from title (`mina`, `room`) |
| `title` | Display name from export filename |
| `source` | Original filename |
| `kind` | `direct` (≤2 senders) or `group` |
| `you` | User identity (`LIFE_CHAT_YOU` or intersection heuristic) |
| `participants` | `(name, count)` sorted by frequency |
| `messages` | Non-system messages |
| `profiles` | `name → StyleProfile` |
| `split_boundaries` | Message indexes for a chronological session split: last 10% of sessions test, previous 10% val, the rest train. Also stores session counts |

### On-disk index (`data/index/`)

- `meta.json` — `{ version, fingerprint, built_at, chats: [...] }`
- `{chat_id}.json` — full `IndexedChat` payload (messages + profiles)

`INDEX_VERSION` (currently `6`) invalidates caches when the schema or indexing logic changes. Each chat payload includes `split_boundaries` and a `session_id` on every message.

### Retrieval types (`retrieve.py`)

- **`Chunk`** — `kind` is `window` or `reply`; holds `query_text`, `prompt_text`, `persona`, `end_idx`
- **`Hit`** — `score` + `Chunk`

---

## 6. Ingestion pipeline

### Export discovery (`iter_exports`)

- Scans `chats/` for `.zip` and `.txt`.
- Zips: reads the preferred `*WhatsApp Chat*.txt` member (UTF-8); media files stay in the zip and are unused.
- Title: strip `WhatsApp Chat with ` from the filename stem.
- Chat ID: lowercase slug of the title.

### Parsing (`parse_whatsapp`)

- **Android:** `D/M/YY, H:MM[:SS] [am/pm] - Sender: body` (2- or 4-digit year, 12h or 24h).
- **iOS:** `[D/M/YY, H:MM[:SS] [am/pm]] Sender: body`.
- `am`/`pm` matches any case, with or without a space, including `a.m.` / `p.m.`. A narrow no-break space (`U+202F`) before `am`/`pm` is a normal space.
- Leading `U+200E` / `U+200F` marks are stripped so they do not hide the header.
- **Date order:** if the first field is > 12, the date is DD/MM. If the second field is > 12, it is MM/DD. If both are ≤ 12, it is DD/MM and `AmbiguousDateOrder` is warned once per export.
- Continuation lines append to the current text bubble.
- `<This message was edited>` is removed; the message text is kept.
- Bodies without `: ` (or matching system prefixes, including missed calls) become `system`.
- Media omitted / file attached → `media` with a short label. Location placeholders and `Contact card omitted` / `.vcf` are media too.
- Deleted messages → `deleted` with empty text.
- Names may contain Unicode, including emoji, as long as the sender split stays on the first `: `.

### Identity (`_detect_you`)

1. If `LIFE_CHAT_YOU` is set and matches a sender (case-insensitive), use that display name.
2. Else prefer names that appear in every loaded chat (intersection), weighted by global count.
3. Else most common sender globally; fallback `"You"`.

### Kind

- ≤ 2 distinct senders → `direct`
- Otherwise → `group`

---

## 7. RAG retrieval

Implemented in `ChatIndex` (`retrieve.py`).

### Chunk types

| Kind | Construction | Role |
|------|----------------|------|
| **window** | Overlapping slices: size `WINDOW_SIZE=12`, stride `WINDOW_STRIDE=6` | Topic/context similarity |
| **reply** | Consecutive text from one person, split when the gap exceeds `BURST_GAP_SECONDS` (180). The previous `CONTEXT_SIZE=8` messages are kept with the burst. Bursts whose own text is under `MIN_CHUNK_CHARS` (15) or only filler (`hmm`, `ooo`, `ok`, `hi`, `good night`) are not indexed | Style exemplars that are not micro-messages |

Tokenization: ASCII words plus Tamil Unicode range (`\u0B80-\u0BFF`), lowercased.

### Scoring

1. BM25 raw score over `query_text`.
2. Recency: `+ 0.2 * (end_idx / n_messages)`.
3. Persona boosts (when not `__group__`):
   - Reply chunk for that persona: `× 1.55`
   - Window that includes that persona: `× 1.15`
   - Other reply chunks: `× 0.35`
4. Deduplicate by first 280 chars of `prompt_text`; keep top `k` (default 6).
5. If nothing scores: fallback to recent persona replies or windows.

`ChatIndex(chat, cutoff=None)` indexes every chunk. When `cutoff` is set, only chunks with `end_idx < cutoff` are kept, so an eval run can index the train portion and leave the test messages out. The running app does not pass a cutoff.

### Live query

The search query is the formatted live session (history + latest user message), capped at `LIVE_HISTORY=6` messages in `Engine.reply()`. Hits that are still filler-only are dropped after scoring.

---

## 8. Generation

Implemented in `generate.py`. Uses the OpenAI Python SDK against OpenRouter or xAI.

### Modes

**Person mode** (default for direct chats)

- System prompt: roleplay as `{persona}`, voice stats from `StyleProfile`, 1–N short bubbles (`N` from `mean_burst`).
- User prompt: retrieved examples + live conversation.
- Expected JSON: `{"messages": ["bubble", ...]}`

**Group mode** (`persona == "__group__"`)

- Simulates the group; never replies as `you`.
- May pick 0–3 members with their own bubbles.
- Expected JSON: `{"replies": [{"sender": "Name", "messages": ["..."]}]}`

### Client behavior

- Sampling: `temperature=0.7`, `top_p=0.9`, `frequency_penalty=0.7`, `presence_penalty=0.5`, `max_tokens=150`. If a provider rejects the penalties, the call is retried without them.
- Prefers `response_format=json_object`; retries without it if the provider rejects it.
- Person and group prompts tell the model to answer the latest message, skip filler-only loops (`Hmm`, `Ooo`, `Ok`, `Good night`), and not repeat a phrase from the last 3 turns.
- Parses fenced JSON or falls back to plain lines as messages.
- Maps fuzzy sender names onto known participants; drops replies as `you`.
- Surfaces friendly errors for 401 / empty credits / missing model.

### Provider selection (`config.py`)

| Signal | Effect |
|--------|--------|
| `LLM_PROVIDER=openrouter` / `xai` | Force provider |
| Key starts with `sk-or-` | OpenRouter |
| `OPENAI_BASE_URL` contains `openrouter.ai` | OpenRouter |
| Else | xAI base URL |

Keys checked in order: `OPENROUTER_API_KEY`, `XAI_API_KEY`, `OPENAI_API_KEY`.  
Models checked in order: `OPENROUTER_MODEL`, `XAI_MODEL`, `OPENAI_MODEL`.  
Defaults: `google/gemini-2.5-flash-lite` (OpenRouter) or `grok-4.7` (xAI).

---

## 9. User interfaces

### Desktop GUI (`ui.py`)

- CustomTkinter, dark WhatsApp-inspired palette.
- Left: chat list, `You:` label, **Rebuild index**.
- Header: title, meta, persona option menu (includes **Whole group** for groups).
- Thread: outgoing/incoming bubbles; status line; composer.
- Indexing and LLM calls run on daemon threads; UI updates via `after(0, ...)`.

Entry points:

```bash
uv run python main.py
uv run python -m life_chat          # defaults to gui
uv run python -m life_chat gui
```

### CLI (`__main__.py`)

| Command | Purpose |
|---------|---------|
| `ingest [--force]` | Parse `chats/` and rebuild/load index; print message, session, and train/val/test counts |
| `search QUERY [--chat ID] [--persona NAME]` | Print top BM25 hits |
| `chat [--chat ID] [--persona NAME]` | Interactive REPL |
| `gui` | Desktop app (default when no subcommand) |

Examples:

```bash
uv run python -m life_chat ingest
uv run python -m life_chat search "good night" --chat mina --persona Mina
uv run python -m life_chat chat --chat mina --persona Mina
```

---

## 10. Configuration

### Environment (`.env`)

```bash
# OpenRouter — https://openrouter.ai/keys
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_MODEL=google/gemini-2.5-flash-lite

# Optional alternate / auto-detected
XAI_API_KEY=
LLM_PROVIDER=          # openrouter | xai
OPENAI_BASE_URL=       # override API base
OPENAI_MODEL=          # override model name

# Your WhatsApp display name (must match export senders)
LIFE_CHAT_YOU=Sam
```

Copy from `.env.example`:

```bash
copy .env.example .env
```

### Tunable constants (`config.py`)

| Constant | Default | Meaning |
|----------|---------|---------|
| `INDEX_VERSION` | `6` | Bump to invalidate cached indexes |
| `SESSION_GAP_HOURS` | `4` | Gap that starts a new session |
| `WINDOW_SIZE` | `12` | Messages per window chunk |
| `WINDOW_STRIDE` | `6` | Window step |
| `CONTEXT_SIZE` | `8` | Messages before a reply exemplar |
| `RETRIEVE_K` | `6` | Hits passed to the LLM |
| `LIVE_HISTORY` | `6` | Live messages included in query/prompt |
| `BURST_GAP_SECONDS` | `180` | Gap that splits a same-sender reply block |
| `MIN_CHUNK_CHARS` | `15` | Minimum reply text kept for retrieval |
| `GEN_TEMPERATURE` | `0.7` | Sampling temperature |
| `GEN_FREQUENCY_PENALTY` | `0.7` | Penalty for repeating tokens |
| `GEN_PRESENCE_PENALTY` | `0.5` | Penalty for tokens already used |

---

## 11. Setup & run

```bash
uv sync
copy .env.example .env
# edit .env with OPENROUTER_API_KEY and LIFE_CHAT_YOU
```

Add exports: WhatsApp → chat → ⋮ → More → Export chat (without media is enough) → place `.zip` or `.txt` in `chats/`.

Run:

```bash
uv run python main.py
```

After adding or changing exports, click **Rebuild index** or run `uv run python -m life_chat ingest --force`.

Console script (from `pyproject.toml`): `life-chat` → `life_chat.__main__:main`.

---

## 12. Testing

```bash
uv run pytest
```

| Test module | Focus |
|-------------|--------|
| `test_parse.py` | Android/iOS headers, multiline, media/system |
| `test_pipeline.py` | Index build (direct/group), retrieval, personas |
| `test_generate.py` | Prompt/parse helpers (mocked where needed) |
| `test_real_exports.py` | Optional checks against real files in `chats/` |

Fixtures live under `tests/fixtures/` (`sample_direct.txt`, `sample_group.txt`).

---

## 13. Privacy & data flow

| Data | Location | Leaves machine? |
|------|----------|-----------------|
| Full WhatsApp exports | `chats/` | No |
| Parsed index + profiles | `data/index/` | No |
| Live session history | In-memory (GUI/CLI) | Only the last 6 lines + retrieved snippets are sent in the LLM request |
| API key | `.env` | Sent as Authorization to the configured provider |

Media binaries inside export zips are never extracted into the index; only text placeholders appear in messages.

---

## 14. Extending the app

### Add a chat

Drop a new export into `chats/` and rebuild the index. Duplicate titles get suffix IDs (`title-2`, …).

### Change the model

Set `OPENROUTER_MODEL` (or `XAI_MODEL`) in `.env`. Cheap options noted in the README include `openai/gpt-4.1-nano` and `google/gemini-3.1-flash-lite`.

### Adjust retrieval quality

Tune `WINDOW_*`, `CONTEXT_SIZE`, `RETRIEVE_K`, and the persona multipliers in `ChatIndex.search()`. After changing indexing structure, bump `INDEX_VERSION`.

### New UI surface

Call `load_engine()` then `Engine.reply(chat_id, persona, history, user_text)`. History is a `list[Message]` for the current session only (not the full archived chat).

### Provider

Any OpenAI-compatible endpoint works via `OPENAI_BASE_URL` + `OPENAI_API_KEY` / model env vars; OpenRouter-specific headers are added when `uses_openrouter()` is true.

---

## Quick reference: key types & entry points

```text
Message          parse.py
StyleProfile     ingest.py
IndexedChat      ingest.py
Chunk / Hit      retrieve.py
ChatIndex        retrieve.py
Engine           pipeline.py
LifeChatApp      ui.py

load_engine()    → Engine
Engine.reply()   → list[(sender, text)]
imitate()        → LLM call
```

This document is the single source of architecture and operational documentation for the app. Day-to-day setup steps also appear in `README.md`.
