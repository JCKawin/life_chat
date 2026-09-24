from life_chat.config import uses_openrouter
from life_chat.generate import _loads_json, _parse_group, _parse_person
from life_chat.ingest import IndexedChat


def test_loads_json_fenced():
    data = _loads_json("```json\n{\"messages\": [\"Hmm\", \"Sure pa\"]}\n```")
    assert data["messages"] == ["Hmm", "Sure pa"]


def test_parse_person_and_group():
    assert _parse_person({"messages": ["Ok", "Bye"]}, "Mina") == [("Mina", "Ok"), ("Mina", "Bye")]
    chat = IndexedChat(
        chat_id="room",
        title="room",
        source="x.txt",
        kind="group",
        you="Sam",
        participants=[("Nia", 10), ("Sam", 2)],
        messages=[],
        profiles={},
    )
    out = _parse_group(
        {"replies": [{"sender": "nia", "messages": ["come da"]}, {"sender": "Sam", "messages": ["no"]}]},
        chat,
    )
    assert out == [("Nia", "come da")]
    assert _parse_person(
        {"messages": [{"role": "assistant", "content": "Hmm"}]},
        "Mina",
    ) == [("Mina", "Hmm")]


def test_openrouter_key_is_detected():
    assert uses_openrouter("sk-or-v1-abc")
    assert not uses_openrouter("xai-abc")
