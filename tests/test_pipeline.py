from pathlib import Path

from life_chat.ingest import build_index
from life_chat.parse import Message
from life_chat.retrieve import GROUP_PERSONA, ChatIndex, format_messages

FIXTURES = Path(__file__).parent / "fixtures"


def test_build_index_direct_and_group(tmp_path: Path):
    chats_dir = tmp_path / "chats"
    chats_dir.mkdir()
    (chats_dir / "WhatsApp Chat with Aslin.txt").write_text(
        (FIXTURES / "sample_direct.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (chats_dir / "WhatsApp Chat with yappp.txt").write_text(
        (FIXTURES / "sample_group.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    chats = build_index(chats_dir)
    ids = {c.chat_id: c for c in chats}
    assert "aslin" in ids
    assert "yappp" in ids
    aslin = ids["aslin"]
    assert aslin.kind == "direct"
    assert aslin.you == "jckawin"
    assert "Aslin" in aslin.profiles
    assert aslin.profiles["Aslin"].n_messages >= 4
    group = ids["yappp"]
    assert group.kind == "group"
    assert group.you == "jckawin"


def test_retriever_finds_persona_replies(tmp_path: Path):
    chats_dir = tmp_path / "chats"
    chats_dir.mkdir()
    (chats_dir / "WhatsApp Chat with Aslin.txt").write_text(
        (FIXTURES / "sample_direct.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    chat = build_index(chats_dir)[0]
    index = ChatIndex(chat)
    live = [
        Message("2020-11-06T10:07", "jckawin", "See this is rexy", "text"),
    ]
    hits = index.search(format_messages(live), persona="Aslin", k=4)
    assert hits
    joined = "\n".join(h.chunk.prompt_text for h in hits)
    assert "Aslin" in joined


def test_group_search_returns_windows(tmp_path: Path):
    chats_dir = tmp_path / "chats"
    chats_dir.mkdir()
    (chats_dir / "WhatsApp Chat with yappp.txt").write_text(
        (FIXTURES / "sample_group.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    chat = build_index(chats_dir)[0]
    index = ChatIndex(chat)
    hits = index.search("come to class", persona=GROUP_PERSONA, k=3)
    assert hits
