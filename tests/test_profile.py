from life_chat.ingest import StyleProfile, build_profile
from life_chat.parse import Message


def _msg(sender: str, text: str) -> Message:
    return Message("2020-01-01T00:00", sender, text, "text")


def test_old_profile_json_keeps_defaults():
    profile = StyleProfile(
        name="Mina",
        n_messages=1,
        median_chars=4,
        mean_chars=4,
        emoji_rate=0,
        mean_burst=1,
        short_rate=1,
        markers=["pa"],
    )
    assert profile.p95_chars == 0.0
    assert profile.p95_burst == 1.0
    assert profile.top_emoji == []
    assert profile.script_ratio == {}
    assert profile.top_phrases == []


def test_style_profile_v2_on_tamil_and_emoji():
    messages = [
        _msg("Mina", "hello there friend"),
        _msg("Mina", "hello there"),
        _msg("Mina", "hello there pal"),
        _msg("Sam", "ok?"),
        _msg("Mina", "வணக்கம் நன்றி"),
        _msg("Mina", "nice 😀"),
        _msg("Mina", "nice 😀👍"),
        _msg("Mina", "sure..."),
        _msg("Mina", "done."),
        _msg("Mina", "really?"),
    ]
    profile = build_profile("Mina", messages)
    assert profile.n_messages == 9
    assert profile.p99_chars >= profile.p95_chars >= profile.median_chars
    assert profile.script_ratio["tamil"] > 0
    assert profile.script_ratio["latin"] > 0
    assert abs(sum(profile.script_ratio.values()) - 1) < 0.02
    assert profile.top_emoji[0] == "😀"
    assert "👍" in profile.top_emoji
    assert profile.lowercase_ratio == 1.0
    assert profile.top_openers[0] == "hello"
    assert "hello there" in profile.top_phrases
    assert profile.ellipsis_rate > 0
    assert profile.ends_with_period_rate > 0
    assert profile.question_rate > 0
    assert profile.p95_burst >= 1
