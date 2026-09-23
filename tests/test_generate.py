from life_chat.config import uses_openrouter
from life_chat.generate import _loads_json, _parse_group, _parse_person
from life_chat.ingest import IndexedChat


def test_loads_json_fenced():
    data = _loads_json("```json\n{\"messages\": [\"Hmm\", \"Sure pa\"]}\n```")
    assert data["messages"] == ["Hmm", "Sure pa"]


def test_parse_person_and_group():
    assert _parse_person({"messages": ["Ok", "Bye"]}, "Aslin") == [("Aslin", "Ok"), ("Aslin", "Bye")]
    chat = IndexedChat(
        chat_id="yappp",
        title="yappp",
        source="x.txt",
        kind="group",
        you="jckawin",
        participants=[("Carolin", 10), ("jckawin", 2)],
        messages=[],
        profiles={},
    )
    out = _parse_group(
        {"replies": [{"sender": "carolin", "messages": ["come da"]}, {"sender": "jckawin", "messages": ["no"]}]},
        chat,
    )
    assert out == [("Carolin", "come da")]
    assert _parse_person(
        {"messages": [{"role": "assistant", "content": "Hmm"}]},
        "Aslin",
    ) == [("Aslin", "Hmm")]


def test_openrouter_key_is_detected():
    assert uses_openrouter("sk-or-v1-abc")
    assert not uses_openrouter("xai-abc")
