from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from rank_bm25 import BM25Okapi

from life_chat.config import (
    BURST_GAP_SECONDS,
    CONTEXT_SIZE,
    MIN_CHUNK_CHARS,
    RETRIEVE_K,
    WINDOW_SIZE,
    WINDOW_STRIDE,
)
from life_chat.ingest import IndexedChat
from life_chat.parse import Message

TOKEN_RE = re.compile(r"[a-z0-9']+|[\u0B80-\u0BFF]+", re.IGNORECASE)
_FILLER_RE = re.compile(
    r"^(?:h+m+|o{2,}|ok(?:ay)?(?:\s+pa)?|hi(?:\s+pa)?|good\s*night(?:\s+pa)?)$",
    re.IGNORECASE,
)

GROUP_PERSONA = "__group__"


def is_meaningful_text(text: str, min_length: int = MIN_CHUNK_CHARS) -> bool:
    """False for empty, ultra-short, or filler-only chat text.

    Filler is hmm / ooo / ok / hi / good night, with optional "pa" and stretched spelling.
    """
    bodies = _body_lines(text)
    if not bodies:
        return False
    if all(_is_filler(body) for body in bodies):
        return False
    joined = _normalize_phrase(" ".join(bodies))
    if len(joined) < min_length or _is_filler(joined):
        return False
    return True


def _body_lines(text: str) -> list[str]:
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()] or [text.strip()]
    bodies: list[str] = []
    for line in raw_lines:
        body = line.split(": ", 1)[-1] if ": " in line else line
        cleaned = _normalize_phrase(body)
        if cleaned:
            bodies.append(cleaned)
    return bodies


def _normalize_phrase(text: str) -> str:
    cleaned = re.sub(r"[^\w\s']+", " ", text.strip().lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_filler(cleaned: str) -> bool:
    return bool(cleaned) and _FILLER_RE.match(cleaned) is not None


def _continues_burst(prev: Message, nxt: Message) -> bool:
    if nxt.sender != prev.sender or nxt.kind != "text" or not nxt.text.strip():
        return False
    prev_dt = _as_datetime(prev.timestamp)
    nxt_dt = _as_datetime(nxt.timestamp)
    if prev_dt is None or nxt_dt is None:
        return True
    return (nxt_dt - prev_dt).total_seconds() <= BURST_GAP_SECONDS


def _as_datetime(timestamp: str) -> datetime | None:
    try:
        return datetime.fromisoformat(timestamp)
    except ValueError:
        return None


@dataclass
class Chunk:
    chat_id: str
    kind: str  # window | reply
    persona: str
    query_text: str
    prompt_text: str
    end_idx: int


@dataclass
class Hit:
    score: float
    chunk: Chunk


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


def format_messages(messages: list[Message], skip_empty: bool = True) -> str:
    lines: list[str] = []
    for msg in messages:
        if msg.kind == "deleted":
            continue
        if msg.kind == "media":
            lines.append(f"{msg.sender}: {msg.text}")
            continue
        body = msg.text.strip()
        if skip_empty and not body:
            continue
        lines.append(f"{msg.sender}: {body}")
    return "\n".join(lines)


class ChatIndex:
    """Sparse RAG index: BM25 over conversation windows and reply exemplars."""

    def __init__(self, chat: IndexedChat, cutoff: int | None = None):
        self.chat = chat
        self.cutoff = cutoff
        self.chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None
        self._tokens: list[list[str]] = []
        self._build()

    def _build(self) -> None:
        messages = self.chat.messages
        n = len(messages)
        if n == 0:
            self._tokens = []
            self._bm25 = BM25Okapi([["empty"]])
            return

        for start in range(0, max(n - 1, 1), WINDOW_STRIDE):
            end = min(start + WINDOW_SIZE, n)
            window = messages[start:end]
            text = format_messages(window)
            if not is_meaningful_text(text):
                continue
            speakers = {m.sender for m in window if m.sender}
            self.chunks.append(
                Chunk(
                    chat_id=self.chat.chat_id,
                    kind="window",
                    persona=" ".join(sorted(speakers)),
                    query_text=text,
                    prompt_text=text,
                    end_idx=end,
                )
            )

        i = 0
        while i < n:
            msg = messages[i]
            if msg.kind != "text" or not msg.sender or not msg.text.strip():
                i += 1
                continue
            person = msg.sender
            j = i + 1
            last = msg
            while j < n and _continues_burst(last, messages[j]):
                last = messages[j]
                j += 1
            burst = [m for m in messages[i:j] if m.kind == "text" and m.text.strip()]
            reply_body = " ".join(m.text.strip() for m in burst)
            ctx = messages[max(0, i - CONTEXT_SIZE) : i]
            if burst and ctx and is_meaningful_text(reply_body):
                context_text = format_messages(ctx)
                reply_text = format_messages(burst)
                self.chunks.append(
                    Chunk(
                        chat_id=self.chat.chat_id,
                        kind="reply",
                        persona=person,
                        query_text=f"{context_text}\n{reply_text}",
                        prompt_text=f"{context_text}\n{reply_text}",
                        end_idx=j,
                    )
                )
            i = j

        if self.cutoff is not None:
            self.chunks = [chunk for chunk in self.chunks if chunk.end_idx < self.cutoff]
        if not self.chunks:
            self._tokens = []
            self._bm25 = BM25Okapi([["empty"]])
            return
        self._tokens = [tokenize(c.query_text) or ["msg"] for c in self.chunks]
        self._bm25 = BM25Okapi(self._tokens)

    def search(
        self,
        query: str,
        persona: str | None = None,
        k: int = RETRIEVE_K,
    ) -> list[Hit]:
        if not self.chunks or self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            tokens = ["hi"]
        scores = self._bm25.get_scores(tokens)
        n = max(len(self.chat.messages), 1)
        ranked: list[Hit] = []
        for idx, raw in enumerate(scores):
            chunk = self.chunks[idx]
            score = float(raw)
            if score <= 0:
                continue
            recency = chunk.end_idx / n
            score = score + 0.2 * recency
            if persona and persona != GROUP_PERSONA:
                if chunk.kind == "reply" and chunk.persona == persona:
                    score *= 1.55
                elif chunk.kind == "window" and persona in chunk.persona:
                    score *= 1.15
                elif chunk.kind == "reply":
                    score *= 0.35
            ranked.append(Hit(score=score, chunk=chunk))
        ranked.sort(key=lambda h: h.score, reverse=True)

        seen: set[str] = set()
        unique: list[Hit] = []
        for hit in ranked:
            if not is_meaningful_text(hit.chunk.prompt_text):
                continue
            key = hit.chunk.prompt_text[:280]
            if key in seen:
                continue
            seen.add(key)
            unique.append(hit)
            if len(unique) >= k:
                break
        if unique:
            return unique
        pool = [
            c
            for c in self.chunks
            if persona and persona != GROUP_PERSONA and c.kind == "reply" and c.persona == persona
        ]
        if not pool:
            pool = [c for c in self.chunks if c.kind == "window"]
        fallback = list(reversed(pool[-k:]))
        return [Hit(score=0.01, chunk=c) for c in fallback]
