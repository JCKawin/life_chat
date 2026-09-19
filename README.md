# life_chat

Drop WhatsApp exports into `chats/` and talk to the people in them. The app indexes every message, retrieves similar moments with BM25, and asks Grok to reply in that person's voice.

## What it does

1. Reads `.zip` or `.txt` WhatsApp exports from `chats/` (media files stay in the zip).
2. Parses Android/iOS transcripts, including multiline bubbles and system lines.
3. Builds a local RAG index of conversation windows and per-person reply examples.
4. On each send, retrieves the closest history and generates a WhatsApp-style reply as that person — or as the whole group.

Your chats never leave the machine except the small retrieved snippets sent to the xAI API.

## Setup

```bash
uv sync
copy .env.example .env
```

Put your SpaceXAI key in `.env`:

```
XAI_API_KEY=xai-...
XAI_MODEL=grok-4.7
LIFE_CHAT_YOU=jckawin
```

Get a key at https://console.x.ai.

To add more chats, in WhatsApp: chat → ⋮ → More → Export chat. Without media is enough. Put the zip (or the `.txt`) in `chats/`.

## Run

Desktop app:

```bash
uv run python main.py
```

CLI:

```bash
uv run python -m life_chat ingest
uv run python -m life_chat search "good night" --chat aslin --persona Aslin
uv run python -m life_chat chat --chat aslin --persona Aslin
```

## How the RAG works

- **Windows** — overlapping 12-message slices of each chat.
- **Reply exemplars** — the 8 messages before a person spoke, plus their actual bubble burst.
- **Retrieval** — BM25 with a boost for the selected persona and newer messages.
- **Generation** — Grok (`grok-4.7` by default) writes 1–3 short bubbles that match that person's length, slang, and emoji habits.

The index lives in `data/index/` and rebuilds when the files in `chats/` change.
