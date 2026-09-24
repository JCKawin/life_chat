from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from life_chat.config import CHATS_DIR, INDEX_DIR, INDEX_VERSION, SESSION_GAP_HOURS, configured_you
from life_chat.parse import Message, chat_id_from_title, parse_whatsapp, title_from_source

Progress = Callable[[str], None]

PHRASE_TOKEN = re.compile(r"[A-Za-z0-9']+|[\u0B80-\u0BFF]+")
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
    p95_chars: float = 0.0
    p99_chars: float = 0.0
    p95_burst: float = 1.0
    lowercase_ratio: float = 0.0
    top_emoji: list[str] = field(default_factory=list)
    ends_with_period_rate: float = 0.0
    ellipsis_rate: float = 0.0
    question_rate: float = 0.0
    script_ratio: dict[str, float] = field(default_factory=dict)
    top_openers: list[str] = field(default_factory=list)
    top_closers: list[str] = field(default_factory=list)
    top_phrases: list[str] = field(default_factory=list)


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
    split_boundaries: dict[str, int] = field(default_factory=dict)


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
        assign_sessions(usable)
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
                split_boundaries=compute_split(usable),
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
        p95_chars=_percentile(lengths, 95),
        p99_chars=_percentile(lengths, 99),
        p95_burst=_percentile(bursts, 95) if bursts else 1.0,
        lowercase_ratio=_lowercase_ratio(texts),
        top_emoji=_top_emoji(texts),
        ends_with_period_rate=_rate(texts, _ends_with_period),
        ellipsis_rate=_rate(texts, lambda text: "..." in text or "…" in text),
        question_rate=_rate(texts, lambda text: "?" in text),
        script_ratio=_script_ratio(texts),
        top_openers=_edge_tokens(texts, first=True),
        top_closers=_edge_tokens(texts, first=False),
        top_phrases=_top_phrases(texts),
    )


def _percentile(values: list[int], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(pct / 100 * len(ordered)) - 1
    return float(ordered[min(max(rank, 0), len(ordered) - 1)])


def _rate(texts: list[str], pred: Callable[[str], bool]) -> float:
    if not texts:
        return 0.0
    return round(sum(1 for text in texts if pred(text)) / len(texts), 3)


def _ends_with_period(text: str) -> bool:
    stripped = text.rstrip()
    return stripped.endswith(".") and not stripped.endswith("..")


def _lowercase_ratio(texts: list[str]) -> float:
    letters = [char for text in texts for char in text if char.isascii() and char.isalpha()]
    if not letters:
        return 0.0
    return round(sum(char.islower() for char in letters) / len(letters), 3)


def _script_ratio(texts: list[str]) -> dict[str, float]:
    latin = tamil = other = 0
    for text in texts:
        for char in text:
            if "\u0b80" <= char <= "\u0bff":
                tamil += 1
            elif char.isascii() and char.isalpha():
                latin += 1
            elif char.isalpha():
                other += 1
    total = latin + tamil + other
    if total == 0:
        return {"latin": 0.0, "tamil": 0.0, "other": 0.0}
    return {
        "latin": round(latin / total, 3),
        "tamil": round(tamil / total, 3),
        "other": round(other / total, 3),
    }


def _top_emoji(texts: list[str], limit: int = 10) -> list[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        for match in EMOJI_RE.finditer(text):
            counts.update(match.group(0))
    return [char for char, _ in counts.most_common(limit)]


def _phrase_tokens(text: str) -> list[str]:
    return [tok.lower() if tok.isascii() else tok for tok in PHRASE_TOKEN.findall(text)]


def _edge_tokens(texts: list[str], *, first: bool, limit: int = 8) -> list[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        tokens = _phrase_tokens(text)
        if not tokens:
            continue
        counts[tokens[0] if first else tokens[-1]] += 1
    return [tok for tok, _ in counts.most_common(limit)]


def _top_phrases(texts: list[str], limit: int = 12) -> list[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        tokens = _phrase_tokens(text)
        for size in (2, 3):
            for index in range(len(tokens) - size + 1):
                counts[" ".join(tokens[index : index + size])] += 1
    return [phrase for phrase, _ in counts.most_common(limit)]


def assign_sessions(messages: list[Message], gap_hours: float = SESSION_GAP_HOURS) -> None:
    """Start a new session when the gap to the previous message is greater than gap_hours."""
    session = 0
    prev: datetime | None = None
    limit = timedelta(hours=gap_hours)
    for msg in messages:
        current = _as_datetime(msg.timestamp)
        if prev is not None and current is not None and current - prev > limit:
            session += 1
        msg.session_id = session
        if current is not None:
            prev = current


def compute_split(messages: list[Message]) -> dict[str, int]:
    """Last 10% of sessions are test, the previous 10% val, the rest train.

    Cuts are message indexes. Sessions stay in export order, which is chronological
    when timestamps increase. A session is never divided across splits.
    """
    order: list[int] = []
    starts: dict[int, int] = {}
    for index, msg in enumerate(messages):
        if msg.session_id not in starts:
            starts[msg.session_id] = index
            order.append(msg.session_id)
    n_train, n_val, n_test = _split_session_counts(len(order))

    def boundary(offset: int) -> int:
        if offset >= len(order):
            return len(messages)
        return starts[order[offset]]

    val_start = boundary(n_train)
    test_start = boundary(n_train + n_val)
    return {
        "train_end": val_start,
        "val_end": test_start,
        "test_start": test_start,
        "n_sessions": len(order),
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
    }


def _split_session_counts(n_sessions: int) -> tuple[int, int, int]:
    if n_sessions <= 0:
        return 0, 0, 0
    n_test = int(n_sessions * 0.1 + 0.5)
    n_val = int(n_sessions * 0.1 + 0.5)
    if n_test + n_val > n_sessions:
        n_test = min(n_test, n_sessions)
        n_val = min(n_val, n_sessions - n_test)
    return n_sessions - n_val - n_test, n_val, n_test


def _as_datetime(timestamp: str) -> datetime | None:
    try:
        return datetime.fromisoformat(timestamp)
    except ValueError:
        return None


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
            "split_boundaries": chat.split_boundaries,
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
                split_boundaries=dict(data.get("split_boundaries") or {}),
            )
        )
    return chats
