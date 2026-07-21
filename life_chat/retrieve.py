from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from life_chat.config import CONTEXT_SIZE, RETRIEVE_K, WINDOW_SIZE, WINDOW_STRIDE
from life_chat.ingest import IndexedChat
from life_chat.parse import Message

TOKEN_RE = re.compile(r"[a-z0-9']+|[\u0B80-\u0BFF]+", re.IGNORECASE)

GROUP_PERSONA = "__group__"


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

    def __init__(self, chat: IndexedChat):
        self.chat = chat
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
            if not text.strip():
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

        by_person: dict[str, int] = {}
        i = 0
        while i < n:
            msg = messages[i]
            if msg.kind != "text" or not msg.sender or not msg.text.strip():
                i += 1
                continue
            person = msg.sender
            j = i + 1
            while j < n and messages[j].sender == person:
                j += 1
            burst = [m for m in messages[i:j] if m.kind == "text" and m.text.strip()]
            ctx = messages[max(0, i - CONTEXT_SIZE) : i]
            if burst and ctx:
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
                by_person[person] = by_person.get(person, 0) + 1
            i = j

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
