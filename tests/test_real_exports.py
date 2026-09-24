import pytest

from life_chat.config import CHATS_DIR
from life_chat.ingest import build_index, iter_exports

pytestmark = pytest.mark.skipif(
    not CHATS_DIR.exists() or not any(CHATS_DIR.glob("*.zip")),
    reason="real WhatsApp zips not present",
)


def test_real_exports_parse_and_index():
    exports = iter_exports(CHATS_DIR)
    assert exports
    chats = build_index(CHATS_DIR)
    assert chats
    assert any(chat.kind == "direct" for chat in chats)
    for chat in chats:
        assert chat.messages
        assert chat.you
        assert "Welcome to the group" not in {name for name, _count in chat.participants}
