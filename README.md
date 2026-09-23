# life_chat

Drop WhatsApp exports into `chats/` and talk to the people in them. The app indexes every message, retrieves similar moments with BM25, and asks a cheap OpenRouter model to reply in that person's voice.

## What it does

1. Reads `.zip` or `.txt` WhatsApp exports from `chats/` (media files stay in the zip).
2. Parses Android/iOS transcripts, including multiline bubbles and system lines.
3. Builds a local RAG index of conversation windows and per-person reply examples.
4. On each send, retrieves the closest history and generates a WhatsApp-style reply as that person — or as the whole group.

Your chats never leave the machine except the small retrieved snippets sent to OpenRouter.

## Setup

```bash
uv sync
copy .env.example .env
```

Put an OpenRouter key in `.env`:

```
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_MODEL=google/gemini-2.5-flash-lite
LIFE_CHAT_YOU=jckawin
```

Get a key at https://openrouter.ai/keys. The default model is Gemini 2.5 Flash Lite (cheap). Other cheap options: `openai/gpt-4.1-nano`, `google/gemini-3.1-flash-lite`.

Exports already in `chats/`:

- personal chat with Aslin
- group chat `yappp`

To add more, in WhatsApp: chat → ⋮ → More → Export chat. Without media is enough. Put the zip (or the `.txt`) in `chats/`.

## Run

Desktop app:

```bash
uv run python main.py
```

Rebuild the index after adding chats, or click **Rebuild index**.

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
- **Generation** — OpenRouter (`google/gemini-2.5-flash-lite` by default) writes 1–3 short bubbles that match that person's length, slang, and emoji habits.

The index lives in `data/index/` and rebuilds when the files in `chats/` change.
