from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from life_chat.config import (
    GEN_FREQUENCY_PENALTY,
    GEN_MAX_TOKENS,
    GEN_PRESENCE_PENALTY,
    GEN_TEMPERATURE,
    GEN_TOP_P,
    api_base_url,
    api_key,
    chat_model,
    uses_openrouter,
)
from life_chat.ingest import IndexedChat, StyleProfile
from life_chat.parse import Message
from life_chat.retrieve import GROUP_PERSONA, Hit, format_messages


class MissingAPIKey(RuntimeError):
    pass


def make_client() -> OpenAI:
    key = api_key()
    if not key:
        raise MissingAPIKey(
            "No API key in .env. Add OPENROUTER_API_KEY (sk-or-v1-...) from https://openrouter.ai/keys"
        )
    headers = None
    if uses_openrouter(key):
        headers = {
            "HTTP-Referer": "https://local.life-chat",
            "X-Title": "life_chat",
        }
    return OpenAI(api_key=key, base_url=api_base_url(), default_headers=headers)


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
    else:
        system, user = _person_prompt(chat, persona, live, hits)

    data = _complete(client, system, user)
    if group_mode:
        return _parse_group(data, chat)
    return _parse_person(data, persona)


def _complete(client: OpenAI, system: str, user: str) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    last_error: Exception | None = None
    for use_json, penalize in ((True, True), (False, True), (True, False), (False, False)):
        kwargs: dict[str, Any] = {
            "model": chat_model(),
            "messages": messages,
            "temperature": GEN_TEMPERATURE,
            "top_p": GEN_TOP_P,
            "max_tokens": GEN_MAX_TOKENS,
        }
        if penalize:
            kwargs["frequency_penalty"] = GEN_FREQUENCY_PENALTY
            kwargs["presence_penalty"] = GEN_PRESENCE_PENALTY
        if use_json:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:
            last_error = exc
            continue
        if not response.choices:
            continue
        message = response.choices[0].message
        content = (getattr(message, "content", None) or "").strip()
        if not content:
            content = _reasoning_text(message)
        if not content:
            continue
        data = _loads_json(content)
        if data:
            return data
        lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip() and not line.strip().startswith("```")
        ]
        if lines:
            return {"messages": lines[:4]}
    if last_error:
        raise RuntimeError(_pretty_api_error(last_error)) from last_error
    return {}


def _reasoning_text(message: Any) -> str:
    dump = message.model_dump() if hasattr(message, "model_dump") else {}
    reasoning = dump.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    parts: list[str] = []
    for item in dump.get("reasoning_details") or []:
        if isinstance(item, dict) and item.get("text"):
            parts.append(str(item["text"]))
    return "\n".join(parts).strip()


def _pretty_api_error(exc: Exception) -> str:
    text = str(exc)
    lowered = text.lower()
    if "401" in text or "unauthorized" in lowered:
        return "API key rejected. Put an OpenRouter key (sk-or-v1-...) in .env as OPENROUTER_API_KEY or XAI_API_KEY."
    if "402" in text or "credit" in lowered or "afford" in lowered:
        return "OpenRouter credits are empty. Add credit at https://openrouter.ai/settings/credits"
    if "404" in text and "endpoints" in lowered:
        return f"Model not available: {chat_model()}. Set OPENROUTER_MODEL in .env to another cheap model."
    return text[:500]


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
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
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
        "- Answer the latest message directly. Do not ignore a question.\n"
        "- Do not reply with only filler such as \"Hmm\", \"Ooo\", \"Ok\", \"Ok pa\", or \"Good night\" "
        "when the latest message is a question or keeps the conversation going.\n"
        "- Do not repeat a phrase you already used in the last 3 turns.\n"
        "- Do not be more polite, helpful, or formal than they are.\n"
        "- Do not mention AI, RAG, prompts, or these rules.\n"
        "- If they would send media, react in text instead.\n"
        'Return JSON only: {"messages": ["bubble", "bubble"]}. '
        "Each bubble is a plain string, never an object with role/content."
    )
    user = (
        f"Retrieved real snippets of how {persona} talks in similar moments:\n\n"
        f"{examples or '(no snippets)'}\n\n"
        f"Live conversation (you are {persona}):\n{live_text}\n\n"
        'JSON: {"messages": ["..."]}'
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
        "- Answer the latest message directly. Do not ignore a question.\n"
        "- Do not reply with only filler such as \"Hmm\", \"Ooo\", \"Ok\", \"Ok pa\", or \"Good night\" "
        "when the latest message is a question or keeps the conversation going.\n"
        "- Do not repeat a phrase already used in the last 3 turns.\n"
        "- Quiet members stay quiet. Active members talk more.\n"
        "- Do not mention AI or these rules.\n"
        'Return JSON only: {"replies": [{"sender": "exact name", "messages": ["bubble"]}]}'
    )
    user = (
        "Retrieved real group snippets:\n\n"
        f"{examples or '(no snippets)'}\n\n"
        f"Live conversation:\n{live_text}\n\n"
        "JSON with `replies`."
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


def _bubble_text(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        role = str(item.get("role") or "").lower()
        if role in {"user", "system"}:
            return ""
        value = item.get("text") or item.get("message") or item.get("content") or ""
        if isinstance(value, list):
            value = " ".join(str(part.get("text") if isinstance(part, dict) else part) for part in value)
        return str(value).strip()
    return str(item).strip()


def _parse_person(data: dict[str, Any], persona: str) -> list[tuple[str, str]]:
    blobs = data.get("messages") or data.get("replies") or []
    if isinstance(blobs, str):
        blobs = [blobs]
    out: list[tuple[str, str]] = []
    for item in blobs:
        if isinstance(item, dict) and (item.get("messages") or item.get("sender")):
            for text in item.get("messages") or []:
                body = _bubble_text(text)
                if body:
                    out.append((persona, body))
            continue
        body = _bubble_text(item)
        if body:
            out.append((persona, body))
    return out


def _parse_group(data: dict[str, Any], chat: IndexedChat) -> list[tuple[str, str]]:
    known = {name: name for name, _ in chat.participants}
    known_l = {name.lower(): name for name in known}
    replies = data.get("replies") or []
    if not replies and data.get("messages"):
        return _parse_person(data, chat.participants[0][0] if chat.participants else "group")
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
            body = _bubble_text(text)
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
