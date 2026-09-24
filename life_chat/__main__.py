from __future__ import annotations

import argparse
import sys
from datetime import datetime

from life_chat.parse import Message
from life_chat.pipeline import load_engine
from life_chat.retrieve import GROUP_PERSONA


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def _print(msg: str) -> None:
    try:
        print(msg)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(msg.encode(encoding, "replace").decode(encoding, "replace"))


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        prog="life-chat",
        description="Imitate people from WhatsApp exports with a local RAG pipeline.",
    )
    sub = parser.add_subparsers(dest="cmd")

    ingest = sub.add_parser("ingest", help="Parse chats/ and rebuild the index")
    ingest.add_argument("--force", action="store_true")

    search = sub.add_parser("search", help="Preview retrieved snippets")
    search.add_argument("query")
    search.add_argument("--chat", help="Chat id (default: first chat)")
    search.add_argument("--persona", help="Person to imitate")

    chat = sub.add_parser("chat", help="CLI chat")
    chat.add_argument("--chat", dest="chat_id")
    chat.add_argument("--persona")

    sub.add_parser("gui", help="Open the desktop app")

    args = parser.parse_args(argv)
    cmd = args.cmd or "gui"

    if cmd == "gui":
        from life_chat.ui import run

        run()
        return 0

    if cmd == "ingest":
        engine = load_engine(progress=_print, force=args.force)
        for item in engine.chats:
            bounds = item.split_boundaries
            _print(
                f"  {item.chat_id:20}  {item.kind:7}  {len(item.messages):6} msgs  "
                f"you={item.you}  sessions={bounds.get('n_sessions', 0)}  "
                f"train/val/test={bounds.get('n_train', 0)}/"
                f"{bounds.get('n_val', 0)}/{bounds.get('n_test', 0)}"
            )
        return 0

    engine = load_engine(progress=_print)
    if not engine.chats:
        print("No chats in chats/. Add WhatsApp .zip or .txt exports.")
        return 1

    chat_id = getattr(args, "chat", None) or getattr(args, "chat_id", None) or engine.chats[0].chat_id
    if chat_id not in {c.chat_id for c in engine.chats}:
        _print("Known chats: " + ", ".join(c.chat_id for c in engine.chats))
        return 1
    item = engine.chat(chat_id)
    persona = getattr(args, "persona", None) or engine.default_persona(item)

    if cmd == "search":
        _print(engine.search_preview(chat_id, args.query, persona=persona))
        return 0

    _print(f"Chatting in {item.title} as {item.you}. Imitating {persona}. Ctrl+C to quit.")
    history: list[Message] = []
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text or text.lower() in {"quit", "exit"}:
            return 0
        try:
            replies = engine.reply(chat_id, persona, history, text)
        except Exception as exc:
            _print(f"error: {exc}")
            continue
        now = datetime.now().isoformat(timespec="minutes")
        history.append(Message(timestamp=now, sender=item.you, text=text, kind="text"))
        if not replies:
            print("(no reply)")
        for sender, body in replies:
            _print(f"{sender}: {body}")
            history.append(Message(timestamp=now, sender=sender, text=body, kind="text"))


if __name__ == "__main__":
    sys.exit(main())
