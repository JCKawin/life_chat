import json
from datetime import datetime, timedelta
from pathlib import Path

from life_chat.config import INDEX_VERSION
from life_chat.ingest import (
    IndexedChat,
    assign_sessions,
    compute_split,
    load_or_build,
    sources_fingerprint,
)
from life_chat.parse import Message
from life_chat.retrieve import ChatIndex

FIXTURES = Path(__file__).parent / "fixtures"


def _msg(when: datetime, sender: str, text: str) -> Message:
    return Message(when.isoformat(timespec="minutes"), sender, text, "text")


def test_old_message_json_defaults_session_id():
    message = Message(**{"timestamp": "2020-01-01T00:00", "sender": "A", "text": "hi", "kind": "text"})
    assert message.session_id == -1


def test_session_gap_is_strictly_greater_than_four_hours():
    start = datetime(2020, 1, 1, 10, 0)
    messages = [
        _msg(start, "A", "one"),
        _msg(start + timedelta(hours=4), "A", "same session"),
        _msg(start + timedelta(hours=8, minutes=1), "B", "next session"),
    ]
    assign_sessions(messages)
    assert [m.session_id for m in messages] == [0, 0, 1]


def test_no_session_lands_in_two_splits():
    start = datetime(2020, 1, 1, 8, 0)
    messages: list[Message] = []
    for session in range(10):
        for step in range(3):
            messages.append(
                _msg(start + timedelta(hours=5 * session, minutes=step), "A" if step % 2 == 0 else "B", f"s{session}-{step}")
            )
    assign_sessions(messages)
    bounds = compute_split(messages)
    assert bounds["n_sessions"] == 10
    assert (bounds["n_train"], bounds["n_val"], bounds["n_test"]) == (8, 1, 1)

    def part(index: int) -> str:
        if index < bounds["train_end"]:
            return "train"
        if index < bounds["test_start"]:
            return "val"
        return "test"

    seen: dict[int, set[str]] = {}
    for index, msg in enumerate(messages):
        seen.setdefault(msg.session_id, set()).add(part(index))
    assert all(len(parts) == 1 for parts in seen.values())
    assert seen[8] == {"val"}
    assert seen[9] == {"test"}
    assert bounds["val_end"] == bounds["test_start"]


def test_cutoff_excludes_later_chunks():
    start = datetime(2020, 1, 1, 10, 0)
    messages = [
        _msg(start + timedelta(minutes=i), "Mina" if i % 2 else "Sam", f"hello mango message number {i} today")
        for i in range(20)
    ]
    assign_sessions(messages)
    chat = IndexedChat(
        chat_id="mina",
        title="Mina",
        source="a.txt",
        kind="direct",
        you="Sam",
        participants=[("Sam", 10), ("Mina", 10)],
        messages=messages,
        split_boundaries=compute_split(messages),
    )
    full = ChatIndex(chat)
    cut = ChatIndex(chat, cutoff=8)
    assert any(chunk.end_idx >= 8 for chunk in full.chunks)
    assert cut.chunks
    assert all(chunk.end_idx < 8 for chunk in cut.chunks)
    assert len(cut.chunks) < len(full.chunks)


def test_old_cache_version_is_rebuilt(tmp_path: Path):
    chats_dir = tmp_path / "chats"
    index_dir = tmp_path / "index"
    chats_dir.mkdir()
    (chats_dir / "WhatsApp Chat with Mina.txt").write_text(
        (FIXTURES / "sample_direct.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    built = load_or_build(chats_dir, index_dir)
    assert built[0].split_boundaries["n_sessions"] >= 1
    payload_path = index_dir / "mina.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload["title"] = "STALE"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")

    cached = load_or_build(chats_dir, index_dir)
    assert cached[0].title == "STALE"

    meta_path = index_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["version"] == INDEX_VERSION
    meta["version"] = INDEX_VERSION - 1
    meta["fingerprint"] = sources_fingerprint(chats_dir)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    rebuilt = load_or_build(chats_dir, index_dir)
    assert rebuilt[0].title == "Mina"
    assert rebuilt[0].messages
    assert rebuilt[0].messages[0].session_id >= 0
    assert "train_end" in rebuilt[0].split_boundaries
