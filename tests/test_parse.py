from pathlib import Path

import pytest

from life_chat.parse import AmbiguousDateOrder, parse_whatsapp, title_from_source, chat_id_from_title

FIXTURES = Path(__file__).parent / "fixtures"


def test_direct_export_kinds_and_multiline():
    text = (FIXTURES / "sample_direct.txt").read_text(encoding="utf-8")
    messages = parse_whatsapp(text)
    kinds = [m.kind for m in messages]
    assert kinds[0] == "system"
    people = [m for m in messages if m.kind != "system"]
    assert people[0].sender == "Mina"
    assert people[0].text == "Thank you"
    note = next(m for m in people if m.text.startswith("Who is Noah"))
    assert "in the group" in note.text
    media = next(m for m in people if m.kind == "media")
    assert media.text == "[sent a photo]"
    deleted = next(m for m in people if m.kind == "deleted")
    assert deleted.sender == "Mina"


def test_group_system_lines_are_not_people():
    text = (FIXTURES / "sample_group.txt").read_text(encoding="utf-8")
    messages = parse_whatsapp(text)
    senders = {m.sender for m in messages if m.kind != "system"}
    assert "Welcome to the group" not in senders
    assert "Sam" in senders
    assert "Rae" in senders
    assert "& Nia Cole" in senders
    assert all(m.kind == "system" or m.sender for m in messages)


def test_user_lines_with_added_are_kept():
    text = "06/11/20, 10:08 am - Mina: I added the notes in the group\n"
    messages = parse_whatsapp(text)
    assert len(messages) == 1
    assert messages[0].kind == "text"
    assert messages[0].sender == "Mina"
    assert "added" in messages[0].text


def test_title_and_id():
    assert title_from_source("WhatsApp Chat with Mina.zip") == "Mina"
    assert chat_id_from_title("room 🗣️💬") == "room"


def _one(text: str):
    messages = parse_whatsapp(text if text.endswith("\n") else text + "\n")
    assert len(messages) == 1
    return messages[0]


def test_android_12h_24h_year_widths_and_case():
    assert _one("06/11/20, 10:08 am - Mina: hi").timestamp == "2020-11-06T10:08"
    assert _one("06/11/20, 10:08 PM - Mina: hi").timestamp == "2020-11-06T22:08"
    assert _one("06/11/20, 10:08 Am - Mina: hi").timestamp == "2020-11-06T10:08"
    assert _one("06/11/20, 10:08am - Mina: hi").timestamp == "2020-11-06T10:08"
    assert _one("06/11/20, 10:08 p.m. - Mina: hi").timestamp == "2020-11-06T22:08"
    assert _one("06/11/20, 22:08 - Mina: hi").timestamp == "2020-11-06T22:08"
    assert _one("06/11/20, 22:08:09 - Mina: hi").timestamp == "2020-11-06T22:08"
    assert _one("06/11/2020, 10:08 pm - Mina: hi").timestamp == "2020-11-06T22:08"
    assert _one("06/11/2020, 22:08 - Mina: hi").timestamp == "2020-11-06T22:08"


def test_ios_bracket_headers():
    ios = _one("[06/11/20, 10:08:09 am] Mina: hi")
    assert ios.timestamp == "2020-11-06T10:08"
    assert ios.sender == "Mina"
    assert _one("[06/11/2020, 22:08:09] நந்தினி: வணக்கம்").sender == "நந்தினி"
    assert _one("[06/11/20, 10:08:09 PM] Mina: hi").timestamp == "2020-11-06T22:08"


def test_bidi_marks_and_narrow_space_do_not_hide_headers():
    lrm = _one("\u200e06/11/20, 10:08 am - Mina: hi")
    assert lrm.sender == "Mina"
    assert lrm.timestamp == "2020-11-06T10:08"
    rlm = _one("\u200f[06/11/20, 10:08:09 AM] Mina: \u200ehi")
    assert rlm.sender == "Mina"
    assert rlm.text == "hi"
    assert _one("06/11/20, 10:08\u202fpm - Mina: hi").timestamp == "2020-11-06T22:08"


def test_date_order_dmy_mdy_and_ambiguous_warning():
    assert _one("13/01/24, 10:08 am - Mina: hi").timestamp == "2024-01-13T10:08"
    assert _one("01/13/24, 10:08 am - Mina: hi").timestamp == "2024-01-13T10:08"
    with pytest.warns(AmbiguousDateOrder):
        msg = _one("06/11/20, 10:08 am - Mina: hi")
    assert msg.timestamp == "2020-11-06T10:08"


def test_edited_marker_is_stripped_and_text_kept():
    assert _one("06/11/20, 10:08 am - Mina: hello <This message was edited>").text == "hello"
    assert _one("06/11/20, 10:08 am - Mina: hello\n<This message was edited>").text == "hello"
    assert _one("13/01/24, 10:08 - Mina: line one\nline two").text == "line one\nline two"


def test_placeholders_and_unicode_names():
    assert _one("13/01/24, 10:08 - Missed voice call").kind == "system"
    assert _one("13/01/24, 10:08 - Missed group video call").kind == "system"
    assert _one("13/01/24, 10:08 - Mina: <attached: location>").text == "[sent a location]"
    assert _one("13/01/24, 10:08 - Mina: location omitted").text == "[sent a location]"
    loc = _one("13/01/24, 10:08 - Mina: location: https://maps.google.com/?q=1,2")
    assert loc.kind == "media"
    assert loc.text == "[sent a location]"
    assert _one("13/01/24, 10:08 - Mina: John.vcf (file attached)").text == "[sent a contact]"
    assert _one("13/01/24, 10:08 - Mina: Contact card omitted").text == "[sent a contact]"
    named = _one("13/01/24, 10:08 - நந்தினி 💕: வணக்கம்")
    assert named.sender == "நந்தினி 💕"
    assert named.text == "வணக்கம்"


def test_existing_fixture_timestamps_stay_dmy():
    text = (FIXTURES / "sample_direct.txt").read_text(encoding="utf-8")
    with pytest.warns(AmbiguousDateOrder):
        messages = parse_whatsapp(text)
    people = [m for m in messages if m.kind != "system"]
    assert people[0].timestamp == "2020-10-20T10:57"
    assert people[0].text == "Thank you"
