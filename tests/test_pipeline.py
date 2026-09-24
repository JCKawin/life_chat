from pathlib import Path

from life_chat.ingest import build_index
from life_chat.parse import Message
from life_chat.retrieve import GROUP_PERSONA, ChatIndex, format_messages

FIXTURES = Path(__file__).parent / "fixtures"


def test_build_index_direct_and_group(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LIFE_CHAT_YOU", "Sam")
    chats_dir = tmp_path / "chats"
    chats_dir.mkdir()
    (chats_dir / "WhatsApp Chat with Mina.txt").write_text(
        (FIXTURES / "sample_direct.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (chats_dir / "WhatsApp Chat with room.txt").write_text(
        (FIXTURES / "sample_group.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    chats = build_index(chats_dir)
    ids = {c.chat_id: c for c in chats}
    assert "mina" in ids
    assert "room" in ids
    mina = ids["mina"]
    assert mina.kind == "direct"
    assert mina.you == "Sam"
    assert "Mina" in mina.profiles
    assert mina.profiles["Mina"].n_messages >= 4
    group = ids["room"]
    assert group.kind == "group"
    assert group.you == "Sam"


def test_retriever_finds_persona_replies(tmp_path: Path):
    chats_dir = tmp_path / "chats"
    chats_dir.mkdir()
    (chats_dir / "WhatsApp Chat with Mina.txt").write_text(
        (FIXTURES / "sample_direct.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    chat = build_index(chats_dir)[0]
    index = ChatIndex(chat)
    live = [
        Message("2020-11-06T10:07", "Sam", "See this picture", "text"),
    ]
    hits = index.search(format_messages(live), persona="Mina", k=4)
    assert hits
    joined = "\n".join(h.chunk.prompt_text for h in hits)
    assert "Mina" in joined


def test_group_search_returns_windows(tmp_path: Path):
    chats_dir = tmp_path / "chats"
    chats_dir.mkdir()
    (chats_dir / "WhatsApp Chat with room.txt").write_text(
        (FIXTURES / "sample_group.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    chat = build_index(chats_dir)[0]
    index = ChatIndex(chat)
    hits = index.search("come to class", persona=GROUP_PERSONA, k=3)
    assert hits
