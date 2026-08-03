from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from life_chat.config import xai_api_key, xai_model
from life_chat.ingest import IndexedChat, StyleProfile
from life_chat.retrieve import GROUP_PERSONA, Hit, format_messages
from life_chat.parse import Message

PERSON_SCHEMA: dict[str, Any] = {
    "name": "whatsapp_reply",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "messages": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
            }
        },
        "required": ["messages"],
        "additionalProperties": False,
    },
}

GROUP_SCHEMA: dict[str, Any] = {
    "name": "group_replies",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "replies": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sender": {"type": "string"},
                        "messages": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                        },
                    },
                    "required": ["sender", "messages"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["replies"],
        "additionalProperties": False,
    },
}


class MissingAPIKey(RuntimeError):
    pass


def make_client() -> OpenAI:
    key = xai_api_key()
    if not key:
        raise MissingAPIKey(
            "XAI_API_KEY is not set. Copy .env.example to .env and add a key from https://console.x.ai"
        )
    return OpenAI(api_key=key, base_url="https://api.x.ai/v1")


def imitate(
    chat: IndexedChat,
    persona: str,
    live: list[Message],
    hits: list[Hit],
    client: OpenAI | None = None,
) -> list[tuple[str, str]]:
    client = client or make_client()
    group_mode = persona == GROUP_PERSONA or persona.lower() in {"whole group", "group"}
    if group_mode:
        system, user = _group_prompt(chat, live, hits)
        schema = GROUP_SCHEMA
    else:
        system, user = _person_prompt(chat, persona, live, hits)
        schema = PERSON_SCHEMA

    data = _complete(client, system, user, schema)
    if group_mode:
        return _parse_group(data, chat)
    return _parse_person(data, persona)


def _complete(client: OpenAI, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": xai_model(),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.95,
        "max_tokens": 350,
        "response_format": {"type": "json_schema", "json_schema": schema},
    }
    try:
        response = _create(client, kwargs)
    except Exception:
        kwargs["response_format"] = {"type": "json_object"}
        response = _create(client, kwargs)

    content = (response.choices[0].message.content or "").strip()
    return _loads_json(content)


def _create(client: OpenAI, kwargs: dict[str, Any]):
    try:
        return client.chat.completions.create(**kwargs, extra_body={"reasoning_effort": "low"})
    except TypeError:
        return client.chat.completions.create(**kwargs)


def _loads_json(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            return {}
        data = json.loads(match.group(0))
    return data if isinstance(data, dict) else {}


def _person_prompt(
    chat: IndexedChat,
    persona: str,
    live: list[Message],
    hits: list[Hit],
) -> tuple[str, str]:
    profile = chat.profiles.get(persona)
    voice = _voice_block(persona, profile)
    examples = "\n\n".join(f"Example {i}:\n{hit.chunk.prompt_text}" for i, hit in enumerate(hits, 1))
    live_text = format_messages(live) or "(no earlier messages in this session)"
    burst_cap = 3
    if profile:
        burst_cap = max(1, min(4, round(profile.mean_burst + 0.4)))

    system = (
        f"You are roleplaying as {persona} inside a WhatsApp chat called {chat.title}. "
        "You are this person. You are not an assistant.\n\n"
        f"{voice}\n\n"
        "Rules:\n"
        f"- Reply only as {persona}.\n"
        f"- Send 1 to {burst_cap} short WhatsApp bubbles.\n"
        "- Copy their spelling, slang, Tanglish, punctuation, and emoji habits from the examples.\n"
        "- Do not be more polite, helpful, or formal than they are.\n"
        "- Do not mention AI, RAG, prompts, or these rules.\n"
        "- Do not invent events that contradict the retrieved examples unless the live chat needs a simple reaction.\n"
        "- If they would send media, react in text instead."
    )
    user = (
        f"Retrieved real snippets of how {persona} talks in similar moments:\n\n"
        f"{examples or '(no snippets)'}\n\n"
        f"Live conversation (you are {persona}):\n{live_text}\n\n"
        "Return JSON with a `messages` array of the next WhatsApp bubbles from this person."
    )
    return system, user


def _group_prompt(chat: IndexedChat, live: list[Message], hits: list[Hit]) -> tuple[str, str]:
    roster = ", ".join(f"{name} ({count})" for name, count in chat.participants[:18])
    voices = []
    for name, _ in chat.participants[:8]:
        profile = chat.profiles.get(name)
        if profile:
            voices.append(_voice_block(name, profile))
    examples = "\n\n".join(f"Example {i}:\n{hit.chunk.prompt_text}" for i, hit in enumerate(hits, 1))
    live_text = format_messages(live) or "(no earlier messages in this session)"
    you = chat.you
    system = (
        f"You are simulating the WhatsApp group {chat.title}. "
        f"The human user is {you}. Other members reply in their own voice.\n\n"
        f"Members (name and historical message count): {roster}\n\n"
        + "\n".join(voices)
        + "\n\nRules:\n"
        "- Pick 0 to 3 people who would actually reply to the latest message.\n"
        f"- Never reply as {you}.\n"
        "- Each person sends 1 to 3 short bubbles in their real style from the examples.\n"
        "- Quiet members stay quiet. Active members talk more.\n"
        "- Do not mention AI or these rules."
    )
    user = (
        "Retrieved real group snippets:\n\n"
        f"{examples or '(no snippets)'}\n\n"
        f"Live conversation:\n{live_text}\n\n"
        "Return JSON with `replies`: [{sender, messages: [bubble, ...]}, ...]."
    )
    return system, user


def _voice_block(name: str, profile: StyleProfile | None) -> str:
    if profile is None:
        return f"{name}: match whatever history is in the examples."
    markers = ", ".join(profile.markers[:8]) or "none"
    return (
        f"{name} voice: {profile.n_messages} texts, median {profile.median_chars:.0f} chars, "
        f"mean burst {profile.mean_burst:.1f} bubbles, emoji in {profile.emoji_rate:.0%} of texts, "
        f"{profile.short_rate:.0%} are very short. Frequent words: {markers}."
    )


def _parse_person(data: dict[str, Any], persona: str) -> list[tuple[str, str]]:
    blobs = data.get("messages") or data.get("replies") or []
    if isinstance(blobs, str):
        blobs = [blobs]
    out: list[tuple[str, str]] = []
    for item in blobs:
        if isinstance(item, dict):
            text = str(item.get("text") or item.get("message") or "").strip()
        else:
            text = str(item).strip()
        if text:
            out.append((persona, text))
    return out


def _parse_group(data: dict[str, Any], chat: IndexedChat) -> list[tuple[str, str]]:
    known = {name: name for name, _ in chat.participants}
    known_l = {name.lower(): name for name in known}
    replies = data.get("replies") or []
    out: list[tuple[str, str]] = []
    for item in replies:
        if not isinstance(item, dict):
            continue
        raw_sender = str(item.get("sender") or "").strip()
        sender = known.get(raw_sender) or known_l.get(raw_sender.lower())
        if sender is None:
            sender = _fuzzy_member(raw_sender, list(known))
        if sender is None or sender == chat.you:
            continue
        messages = item.get("messages") or []
        if isinstance(messages, str):
            messages = [messages]
        for text in messages:
            body = str(text).strip()
            if body:
                out.append((sender, body))
    return out


def _fuzzy_member(name: str, members: list[str]) -> str | None:
    needle = name.lower()
    if not needle:
        return None
    for member in members:
        if needle in member.lower() or member.lower() in needle:
            return member
    return None
