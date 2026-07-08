from __future__ import annotations

import hashlib
import json
import re
import statistics
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from life_chat.config import CHATS_DIR, INDEX_DIR, INDEX_VERSION, configured_you
from life_chat.parse import Message, chat_id_from_title, parse_whatsapp, title_from_source

Progress = Callable[[str], None]

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U0001F1E0-\U0001F1FF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]+"
)
STOP = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "is", "it",
    "i", "u", "ur", "im", "i'm", "you", "me", "my", "we", "ok", "okay", "yes",
    "no", "hmm", "hmmm", "pa", "da", "la", "na", "ah", "oh", "bro", "hi", "hey",
}


@dataclass
class StyleProfile:
    name: str
    n_messages: int
    median_chars: float
    mean_chars: float
    emoji_rate: float
    mean_burst: float
    short_rate: float
    markers: list[str]


@dataclass
class IndexedChat:
    chat_id: str
    title: str
    source: str
    kind: str  # direct | group
    you: str
    participants: list[tuple[str, int]]
    messages: list[Message]
    profiles: dict[str, StyleProfile] = field(default_factory=dict)


def sources_fingerprint(chats_dir: Path = CHATS_DIR) -> str:
    digest = hashlib.sha256()
    digest.update(f"v{INDEX_VERSION}".encode())
    if not chats_dir.exists():
        return digest.hexdigest()[:16]
    for path in sorted(chats_dir.iterdir()):
        if path.suffix.lower() not in {".zip", ".txt"}:
            continue
        stat = path.stat()
        digest.update(path.name.encode("utf-8", "surrogateescape"))
        digest.update(str(stat.st_size).encode())
        digest.update(str(stat.st_mtime_ns).encode())
    return digest.hexdigest()[:16]


def load_or_build(
    chats_dir: Path = CHATS_DIR,
    index_dir: Path = INDEX_DIR,
    progress: Progress | None = None,
    force: bool = False,
) -> list[IndexedChat]:
    index_dir.mkdir(parents=True, exist_ok=True)
    meta_path = index_dir / "meta.json"
    fingerprint = sources_fingerprint(chats_dir)
    if not force and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") == fingerprint and meta.get("version") == INDEX_VERSION:
            if progress:
                progress("Loading cached index...")
            return _load_all(index_dir)

    if progress:
        progress("Indexing WhatsApp exports...")
    chats = build_index(chats_dir, progress=progress)
    _save_all(index_dir, chats, fingerprint)
    if progress:
        progress(f"Indexed {sum(len(c.messages) for c in chats)} messages.")
    return chats


def build_index(chats_dir: Path = CHATS_DIR, progress: Progress | None = None) -> list[IndexedChat]:
    exports = list(iter_exports(chats_dir))
    if not exports:
        return []

    parsed: list[tuple[str, str, list[Message]]] = []
    for source, title, text in exports:
        if progress:
            progress(f"Parsing {title}...")
        parsed.append((source, title, parse_whatsapp(text)))

    you = _detect_you(parsed)
    chats: list[IndexedChat] = []
    used_ids: dict[str, int] = {}
    for source, title, messages in parsed:
        usable = [m for m in messages if m.kind != "system"]
        senders = Counter(m.sender for m in usable if m.sender)
        kind = "direct" if len(senders) <= 2 else "group"
        base_id = chat_id_from_title(title)
        n = used_ids.get(base_id, 0)
        used_ids[base_id] = n + 1
        chat_id = base_id if n == 0 else f"{base_id}-{n+1}"
        participants = senders.most_common()
        profiles = {name: build_profile(name, usable) for name, _ in participants}
        chats.append(
            IndexedChat(
                chat_id=chat_id,
                title=title,
                source=source,
                kind=kind,
                you=you if you in senders else (participants[0][0] if participants else you),
                participants=participants,
                messages=usable,
                profiles=profiles,
            )
        )
    return chats


def iter_exports(chats_dir: Path) -> list[tuple[str, str, str]]:
    if not chats_dir.exists():
        return []
    out: list[tuple[str, str, str]] = []
    for path in sorted(chats_dir.iterdir(), key=lambda p: p.name.lower()):
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                names = [
                    name
                    for name in archive.namelist()
                    if name.lower().endswith(".txt") and not name.startswith("__")
                ]
                if not names:
                    continue
                preferred = next((n for n in names if "WhatsApp Chat" in n), names[0])
                text = archive.read(preferred).decode("utf-8")
            out.append((path.name, title_from_source(path.name), text))
        elif path.suffix.lower() == ".txt":
            out.append((path.name, title_from_source(path.name), path.read_text(encoding="utf-8")))
    return out


def build_profile(name: str, messages: list[Message]) -> StyleProfile:
    texts: list[str] = []
    bursts: list[int] = []
    current = 0
    prev: str | None = None
    for msg in messages:
        if msg.sender != name or msg.kind != "text":
            if current:
                bursts.append(current)
                current = 0
            prev = msg.sender
            continue
        body = msg.text.strip()
        if body:
            texts.append(body)
        if prev == name:
            current += 1
        else:
            if current:
                bursts.append(current)
            current = 1
        prev = name
    if current:
        bursts.append(current)

    lengths = [len(t) for t in texts] or [0]
    emoji_msgs = sum(1 for t in texts if EMOJI_RE.search(t))
    short = sum(1 for n in lengths if n <= 20)
    return StyleProfile(
        name=name,
        n_messages=len(texts),
        median_chars=float(statistics.median(lengths)),
        mean_chars=round(statistics.mean(lengths), 1),
        emoji_rate=round(emoji_msgs / max(len(texts), 1), 3),
        mean_burst=round(statistics.mean(bursts), 2) if bursts else 1.0,
        short_rate=round(short / max(len(lengths), 1), 3),
        markers=_markers(texts),
    )


def _markers(texts: list[str], limit: int = 12) -> list[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        for token in re.findall(r"[a-zA-Z']+", text.lower()):
            if len(token) < 2 or token in STOP:
                continue
            counts[token] += 1
    return [w for w, _ in counts.most_common(limit)]


def _detect_you(parsed: list[tuple[str, str, list[Message]]]) -> str:
    configured = configured_you()
    names_per_chat: list[set[str]] = []
    global_counts: Counter[str] = Counter()
    for _, _, messages in parsed:
        names = {m.sender for m in messages if m.sender and m.kind != "system"}
        names_per_chat.append(names)
        global_counts.update(names)

    if configured:
        for names in names_per_chat:
            if any(n.lower() == configured.lower() for n in names):
                return next(n for n in names if n.lower() == configured.lower())
        return configured

    if names_per_chat:
        common = set.intersection(*names_per_chat) if len(names_per_chat) > 1 else names_per_chat[0]
        if common:
            return max(common, key=lambda n: global_counts[n])
    return global_counts.most_common(1)[0][0] if global_counts else "You"


def _save_all(index_dir: Path, chats: list[IndexedChat], fingerprint: str) -> None:
    for old in index_dir.glob("*.json"):
        old.unlink()
    for chat in chats:
        payload = {
            "chat_id": chat.chat_id,
            "title": chat.title,
            "source": chat.source,
            "kind": chat.kind,
            "you": chat.you,
            "participants": chat.participants,
            "profiles": {k: asdict(v) for k, v in chat.profiles.items()},
            "messages": [asdict(m) for m in chat.messages],
        }
        path = index_dir / f"{chat.chat_id}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    meta = {
        "version": INDEX_VERSION,
        "fingerprint": fingerprint,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "chats": [c.chat_id for c in chats],
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _load_all(index_dir: Path) -> list[IndexedChat]:
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    chats: list[IndexedChat] = []
    for chat_id in meta.get("chats", []):
        path = index_dir / f"{chat_id}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        messages = [Message(**m) for m in data["messages"]]
        profiles = {k: StyleProfile(**v) for k, v in data.get("profiles", {}).items()}
        chats.append(
            IndexedChat(
                chat_id=data["chat_id"],
                title=data["title"],
                source=data["source"],
                kind=data["kind"],
                you=data["you"],
                participants=[tuple(p) for p in data["participants"]],
                messages=messages,
                profiles=profiles,
            )
        )
    return chats
