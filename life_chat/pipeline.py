from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from life_chat.config import LIVE_HISTORY, RETRIEVE_K
from life_chat.generate import imitate
from life_chat.ingest import IndexedChat, load_or_build
from life_chat.parse import Message
from life_chat.retrieve import GROUP_PERSONA, ChatIndex, format_messages

Progress = Callable[[str], None]


@dataclass
class Engine:
    chats: list[IndexedChat]
    indexes: dict[str, ChatIndex]

    def chat(self, chat_id: str) -> IndexedChat:
        for item in self.chats:
            if item.chat_id == chat_id:
                return item
        raise KeyError(chat_id)

    def default_persona(self, chat: IndexedChat) -> str:
        if chat.kind == "group":
            return GROUP_PERSONA
        for name, _ in chat.participants:
            if name != chat.you:
                return name
        return chat.participants[0][0] if chat.participants else chat.you

    def personas(self, chat: IndexedChat) -> list[tuple[str, str]]:
        """(id, label) including whole-group for groups."""
        items: list[tuple[str, str]] = []
        if chat.kind == "group":
            items.append((GROUP_PERSONA, "Whole group"))
        for name, count in chat.participants:
            if name == chat.you:
                continue
            items.append((name, f"{name}  ·  {count}"))
        return items

    def reply(
        self,
        chat_id: str,
        persona: str,
        history: list[Message],
        user_text: str,
    ) -> list[tuple[str, str]]:
        chat = self.chat(chat_id)
        now = datetime.now().isoformat(timespec="minutes")
        user_msg = Message(timestamp=now, sender=chat.you, text=user_text, kind="text")
        live = (history + [user_msg])[-LIVE_HISTORY:]
        query = format_messages(live)
        hits = self.indexes[chat_id].search(query, persona=persona, k=RETRIEVE_K)
        return imitate(chat, persona, live, hits)

    def search_preview(self, chat_id: str, query: str, persona: str | None = None) -> str:
        hits = self.indexes[chat_id].search(query, persona=persona, k=5)
        if not hits:
            return "(no hits)"
        parts = []
        for i, hit in enumerate(hits, 1):
            parts.append(f"#{i}  score={hit.score:.2f}  {hit.chunk.kind}/{hit.chunk.persona}\n{hit.chunk.prompt_text}")
        return "\n\n-----\n\n".join(parts)


def load_engine(progress: Progress | None = None, force: bool = False) -> Engine:
    chats = load_or_build(progress=progress, force=force)
    if progress:
        progress("Building retrievers...")
    indexes = {chat.chat_id: ChatIndex(chat) for chat in chats}
    if progress:
        n = sum(len(c.messages) for c in chats)
        progress(f"Ready · {len(chats)} chats · {n} messages")
    return Engine(chats=chats, indexes=indexes)
