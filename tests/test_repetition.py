from datetime import datetime, timedelta

from life_chat.config import LIVE_HISTORY
from life_chat.generate import _complete, _person_prompt
from life_chat.ingest import IndexedChat
from life_chat.parse import Message
from life_chat.pipeline import Engine
from life_chat.retrieve import ChatIndex, is_meaningful_text


def _at(minutes: int, sender: str, text: str) -> Message:
    stamp = (datetime(2020, 1, 1, 10, 0) + timedelta(minutes=minutes)).isoformat(timespec="minutes")
    return Message(stamp, sender, text, "text")


def _chat(messages: list[Message]) -> IndexedChat:
    return IndexedChat(
        chat_id="mina",
        title="Mina",
        source="a.txt",
        kind="direct",
        you="Sam",
        participants=[("Sam", 2), ("Mina", 2)],
        messages=messages,
    )


def test_filler_and_short_text_are_not_meaningful():
    assert not is_meaningful_text("Hmm")
    assert not is_meaningful_text("Ooo")
    assert not is_meaningful_text("Ok pa")
    assert not is_meaningful_text("hmmm")
    assert not is_meaningful_text("good night pa")
    assert not is_meaningful_text("Mina: Hmm\nMina: Ok")
    assert is_meaningful_text("I like blue more than any other color")


def test_filler_replies_are_not_retrieved():
    messages = [
        _at(0, "Sam", "what is your favorite color?"),
        _at(1, "Mina", "Hmm"),
        _at(2, "Sam", "please tell me the color"),
        _at(3, "Mina", "I like blue more than any other color"),
        _at(20, "Sam", "say something"),
        _at(21, "Mina", "Ok pa"),
    ]
    index = ChatIndex(_chat(messages))
    mina_replies = [chunk for chunk in index.chunks if chunk.kind == "reply" and chunk.persona == "Mina"]
    assert len(mina_replies) == 1
    assert "blue" in mina_replies[0].prompt_text
    hits = index.search("what is your favorite color", persona="Mina", k=4)
    assert hits
    assert any("blue" in hit.chunk.prompt_text for hit in hits)
    assert all(not hit.chunk.prompt_text.strip().endswith("Hmm") for hit in hits)


def test_short_line_within_three_minutes_joins_the_real_reply():
    messages = [
        _at(0, "Sam", "what is your favorite color?"),
        _at(1, "Mina", "Hmm"),
        _at(2, "Mina", "I like blue more than any other color"),
    ]
    index = ChatIndex(_chat(messages))
    replies = [chunk.prompt_text for chunk in index.chunks if chunk.kind == "reply"]
    assert len(replies) == 1
    assert "Hmm" in replies[0]
    assert "blue" in replies[0]


def test_gap_over_three_minutes_splits_reply_blocks():
    messages = [
        _at(0, "Sam", "tell me about class tomorrow please"),
        _at(1, "Mina", "today not have social class at all"),
        _at(11, "Mina", "we can meet after the evening class"),
    ]
    index = ChatIndex(_chat(messages))
    replies = [chunk for chunk in index.chunks if chunk.kind == "reply" and chunk.persona == "Mina"]
    assert len(replies) == 2
    assert "social class" in replies[0].prompt_text
    assert "evening class" in replies[1].prompt_text
    assert "evening class" not in replies[0].prompt_text


def test_prompt_forbids_filler_loops():
    system, _user = _person_prompt(_chat([]), "Mina", [], [])
    assert "Do not ignore a question" in system
    assert "Hmm" in system
    assert "last 3 turns" in system


def test_sampling_penalizes_repeated_tokens():
    seen: dict = {}

    class Completions:
        def create(self, **kwargs):
            seen.update(kwargs)
            message = type("M", (), {"content": '{"messages": ["I like blue"]}'})()
            choice = type("C", (), {"message": message})()
            return type("R", (), {"choices": [choice]})()

    client = type("Client", (), {})()
    client.chat = type("Chat", (), {"completions": Completions()})()
    data = _complete(client, "sys", "user")
    assert data["messages"] == ["I like blue"]
    assert seen["temperature"] >= 0.7
    assert seen["frequency_penalty"] >= 0.6
    assert seen["presence_penalty"] >= 0.3
    assert seen["top_p"] == 0.9
    assert seen["max_tokens"] == 150


def test_unsupported_penalties_are_retried_without_them():
    calls: list[dict] = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if "frequency_penalty" in kwargs:
                raise RuntimeError("unsupported frequency_penalty")
            message = type("M", (), {"content": '{"messages": ["blue"]}'})()
            choice = type("C", (), {"message": message})()
            return type("R", (), {"choices": [choice]})()

    client = type("Client", (), {})()
    client.chat = type("Chat", (), {"completions": Completions()})()
    assert _complete(client, "sys", "user")["messages"] == ["blue"]
    assert "frequency_penalty" not in calls[-1]


def test_live_prompt_keeps_only_recent_turns(monkeypatch):
    captured: dict = {}

    def fake_imitate(chat, persona, live, hits, client=None):
        captured["live"] = live
        return [("Mina", "blue")]

    monkeypatch.setattr("life_chat.pipeline.imitate", fake_imitate)
    messages = [_at(i, "Mina", f"a real earlier sentence number {i}") for i in range(4)]
    chat = _chat(messages)
    engine = Engine(chats=[chat], indexes={"mina": ChatIndex(chat)})
    history = [_at(30 + i, "Sam", f"older line {i} about the plan") for i in range(10)]
    engine.reply("mina", "Mina", history, "what color do you like?")
    assert LIVE_HISTORY == 6
    assert len(captured["live"]) == 6
    assert captured["live"][-1].text == "what color do you like?"
    assert captured["live"][0].text == "older line 5 about the plan"
