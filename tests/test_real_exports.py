import pytest

from life_chat.config import CHATS_DIR
from life_chat.ingest import build_index, iter_exports

pytestmark = pytest.mark.skipif(
    not CHATS_DIR.exists() or not any(CHATS_DIR.glob("*.zip")),
    reason="real WhatsApp zips not present",
)


def test_real_exports_parse_and_index():
    exports = iter_exports(CHATS_DIR)
    assert len(exports) >= 2
    chats = build_index(CHATS_DIR)
    ids = {c.chat_id: c for c in chats}
    assert "aslin" in ids
    aslin = ids["aslin"]
    assert aslin.kind == "direct"
    assert aslin.you.lower() == "jckawin"
    assert aslin.profiles["Aslin"].n_messages > 1000
    group = next(c for c in chats if c.kind == "group")
    assert len(group.participants) > 5
    # no leaked system-as-sender
    for chat in chats:
        assert "Welcome to the group" not in {p[0] for p in chat.participants}
