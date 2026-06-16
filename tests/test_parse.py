from pathlib import Path

from life_chat.parse import parse_whatsapp, title_from_source, chat_id_from_title

FIXTURES = Path(__file__).parent / "fixtures"


def test_direct_export_kinds_and_multiline():
    text = (FIXTURES / "sample_direct.txt").read_text(encoding="utf-8")
    messages = parse_whatsapp(text)
    kinds = [m.kind for m in messages]
    assert kinds[0] == "system"
    people = [m for m in messages if m.kind != "system"]
    assert people[0].sender == "Aslin"
    assert people[0].text == "Thank you"
    abhi = next(m for m in people if m.text.startswith("Who is Abhi"))
    assert "in the group" in abhi.text
    media = next(m for m in people if m.kind == "media")
    assert media.text == "[sent a photo]"
    deleted = next(m for m in people if m.kind == "deleted")
    assert deleted.sender == "Aslin"


def test_group_system_lines_are_not_people():
    text = (FIXTURES / "sample_group.txt").read_text(encoding="utf-8")
    messages = parse_whatsapp(text)
    senders = {m.sender for m in messages if m.kind != "system"}
    assert "Welcome to the group" not in senders
    assert "jckawin" in senders
    assert "+91 98417 44942" in senders
    assert "& Carolin AC" in senders
    assert all(m.kind == "system" or m.sender for m in messages)


def test_user_lines_with_added_are_kept():
    text = "06/11/20, 10:08 am - Aslin: I added the notes in the group\n"
    messages = parse_whatsapp(text)
    assert len(messages) == 1
    assert messages[0].kind == "text"
    assert messages[0].sender == "Aslin"
    assert "added" in messages[0].text


def test_title_and_id():
    assert title_from_source("WhatsApp Chat with Aslin.zip") == "Aslin"
    assert chat_id_from_title("yappp 🗣️💬") == "yappp"
