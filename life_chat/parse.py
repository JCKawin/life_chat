from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ANDROID_LINE = re.compile(
    r"^(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:[\u202f\u00a0\s]?[APap][Mm])?)\s+-\s+"
    r"(?P<body>.*)$"
)
IOS_LINE = re.compile(
    r"^\[(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:[\u202f\u00a0\s]?[APap][Mm])?)\]\s+"
    r"(?P<body>.*)$"
)

SYSTEM_PREFIXES = (
    "messages and calls are end-to-end encrypted",
    "welcome to the group:",
    "waiting for this message",
    "you created group",
    "you were added",
    "you're now an admin",
    "missed voice call",
    "missed video call",
)

DELETED = re.compile(r"^This message was deleted\.?$", re.IGNORECASE)
MEDIA_OMITTED = re.compile(
    r"<(?:Media|image|video|audio|sticker|GIF|document) omitted>",
    re.IGNORECASE,
)
FILE_ATTACHED = re.compile(r"^(?P<name>.+?) \((?:file attached)\)$", re.IGNORECASE)


@dataclass(slots=True)
class Message:
    timestamp: str
    sender: str
    text: str
    kind: str  # text | media | deleted | system


def title_from_source(source_name: str) -> str:
    stem = Path(source_name).stem
    stem = re.sub(r"^WhatsApp Chat with\s+", "", stem, flags=re.IGNORECASE)
    return stem.strip() or stem


def chat_id_from_title(title: str) -> str:
    cleaned = re.sub(r"[^\w\s-]+", "", title, flags=re.UNICODE)
    slug = re.sub(r"[\s_]+", "-", cleaned.strip().lower()).strip("-")
    return slug or "chat"


def parse_whatsapp(text: str) -> list[Message]:
    """Parse a WhatsApp .txt export into messages, including multiline bodies."""
    messages: list[Message] = []
    current: Message | None = None

    for raw in text.splitlines():
        line = raw.rstrip("\r")
        parsed = _match_header(line)
        if parsed is None:
            if current is not None and current.kind == "text":
                current.text = f"{current.text}\n{line}" if current.text else line
            continue
        if current is not None:
            messages.append(current)
        current = _message_from_header(*parsed)

    if current is not None:
        messages.append(current)
    return messages


def _match_header(line: str) -> tuple[str, str, str] | None:
    for pattern in (ANDROID_LINE, IOS_LINE):
        match = pattern.match(line)
        if match:
            return match.group("date"), match.group("time"), match.group("body")
    return None


def _message_from_header(date: str, time: str, body: str) -> Message:
    ts = _parse_timestamp(date, time)
    if _is_system(body):
        return Message(timestamp=ts, sender="", text=body, kind="system")

    sender, text = body.split(": ", 1)
    sender = sender.strip()
    kind, text = _classify_body(text)
    return Message(timestamp=ts, sender=sender, text=text, kind=kind)


def _is_system(body: str) -> bool:
    lowered = body.lower()
    if any(lowered.startswith(prefix) for prefix in SYSTEM_PREFIXES):
        return True
    return ": " not in body


def _classify_body(text: str) -> tuple[str, str]:
    stripped = text.strip()
    if DELETED.match(stripped):
        return "deleted", ""
    attached = FILE_ATTACHED.match(stripped)
    if attached:
        return "media", _media_label(attached.group("name"))
    if MEDIA_OMITTED.search(stripped):
        return "media", "[sent media]"
    omitted = stripped.lower()
    if omitted in {"image omitted", "video omitted", "audio omitted", "sticker omitted", "gif omitted"}:
        return "media", _media_label(omitted)
    return "text", text


def _media_label(name: str) -> str:
    lower = name.lower()
    if lower.startswith("img-") or "image" in lower:
        return "[sent a photo]"
    if lower.startswith("vid-") or "video" in lower:
        return "[sent a video]"
    if lower.startswith(("ptt-", "aud-")) or "audio" in lower or lower.endswith(".opus"):
        return "[sent a voice note]"
    if lower.startswith("stk-") or "sticker" in lower or lower.endswith(".webp"):
        return "[sent a sticker]"
    if lower.endswith((".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".txt", ".zip")):
        return "[sent a document]"
    if lower.endswith(".vcf"):
        return "[sent a contact]"
    return "[sent media]"


def _parse_timestamp(date: str, time: str) -> str:
    normalized = (
        time.replace("\u202f", " ")
        .replace("\xa0", " ")
        .replace(".", "")
        .strip()
    )
    normalized = re.sub(r"\s+", " ", normalized)
    combined = f"{date} {normalized}"
    for fmt in (
        "%d/%m/%y %I:%M %p",
        "%d/%m/%Y %I:%M %p",
        "%d/%m/%y %I:%M:%S %p",
        "%d/%m/%Y %I:%M:%S %p",
        "%d/%m/%y %H:%M",
        "%d/%m/%Y %H:%M",
        "%d/%m/%y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
    ):
        try:
            return datetime.strptime(combined, fmt).isoformat(timespec="minutes")
        except ValueError:
            continue
    return combined
