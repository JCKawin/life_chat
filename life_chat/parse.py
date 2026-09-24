from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ANDROID_LINE = re.compile(
    r"^(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:[\u202f\u00a0\s]?[APap]\.?[Mm]\.?)?)\s+-\s+"
    r"(?P<body>.*)$"
)
IOS_LINE = re.compile(
    r"^\[(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:[\u202f\u00a0\s]?[APap]\.?[Mm]\.?)?)\]\s+"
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
EDITED_MARK = re.compile(r"<This message was edited>", re.IGNORECASE)
LOCATION_BODY = re.compile(
    r"^(?:<attached:\s*location>|location omitted|live location shared\b.*|location:\s*https?://\S+)$",
    re.IGNORECASE,
)
CONTACT_OMITTED = re.compile(r"^contact card omitted$", re.IGNORECASE)
_BIDI_MARKS = ("\u200e", "\u200f")
_AMPM_RE = re.compile(r"(?<=\d)\s*([ap])\.?\s*m\.?", re.IGNORECASE)

_DMY_FORMATS = (
    "%d/%m/%y %I:%M %p",
    "%d/%m/%Y %I:%M %p",
    "%d/%m/%y %I:%M:%S %p",
    "%d/%m/%Y %I:%M:%S %p",
    "%d/%m/%y %H:%M",
    "%d/%m/%Y %H:%M",
    "%d/%m/%y %H:%M:%S",
    "%d/%m/%Y %H:%M:%S",
)
_MDY_FORMATS = (
    "%m/%d/%y %I:%M %p",
    "%m/%d/%Y %I:%M %p",
    "%m/%d/%y %I:%M:%S %p",
    "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%y %H:%M",
    "%m/%d/%Y %H:%M",
    "%m/%d/%y %H:%M:%S",
    "%m/%d/%Y %H:%M:%S",
)


class AmbiguousDateOrder(UserWarning):
    """Both date fields are <= 12, so the export is read as DD/MM/YYYY."""


@dataclass(slots=True)
class Message:
    timestamp: str
    sender: str
    text: str
    kind: str  # text | media | deleted | system
    session_id: int = -1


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

    ambiguous = False
    for raw in text.splitlines():
        line = _strip_bidi(raw.rstrip("\r"))
        parsed = _match_header(line)
        if parsed is None:
            if current is not None and current.kind == "text":
                current.text = f"{current.text}\n{line}" if current.text else line
            continue
        if current is not None:
            messages.append(_finalize(current))
        current, was_ambiguous = _message_from_header(*parsed)
        ambiguous = ambiguous or was_ambiguous

    if current is not None:
        messages.append(_finalize(current))
    if ambiguous:
        warnings.warn(
            "Ambiguous numeric date treated as DD/MM/YYYY (both fields are <= 12).",
            AmbiguousDateOrder,
            stacklevel=2,
        )
    return messages


def _match_header(line: str) -> tuple[str, str, str] | None:
    for pattern in (ANDROID_LINE, IOS_LINE):
        match = pattern.match(line)
        if match:
            return match.group("date"), match.group("time"), match.group("body")
    return None


def _message_from_header(date: str, time: str, body: str) -> tuple[Message, bool]:
    ts, ambiguous = _parse_timestamp(date, time)
    if _is_system(body):
        return Message(timestamp=ts, sender="", text=body, kind="system"), ambiguous

    sender, text = body.split(": ", 1)
    sender = sender.strip()
    kind, text = _classify_body(text)
    return Message(timestamp=ts, sender=sender, text=text, kind=kind), ambiguous


def _strip_bidi(line: str) -> str:
    for mark in _BIDI_MARKS:
        if mark in line:
            line = line.replace(mark, "")
    return line


def _finalize(message: Message) -> Message:
    if message.kind == "text" and EDITED_MARK.search(message.text):
        message.text = _strip_edited(message.text)
    return message


def _strip_edited(text: str) -> str:
    lines: list[str] = []
    for line in text.split("\n"):
        if not EDITED_MARK.search(line):
            lines.append(line)
            continue
        cleaned = EDITED_MARK.sub(" ", line)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines).strip()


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
    if LOCATION_BODY.match(stripped):
        return "media", "[sent a location]"
    if CONTACT_OMITTED.match(stripped):
        return "media", "[sent a contact]"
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


def _parse_timestamp(date: str, time: str) -> tuple[str, bool]:
    normalized = (
        time.replace("\u202f", " ")
        .replace("\xa0", " ")
        .strip()
    )
    normalized = _AMPM_RE.sub(lambda m: f" {m.group(1).upper()}M", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    order, ambiguous = _date_order(date)
    combined = f"{date} {normalized}"
    formats = _MDY_FORMATS if order == "mdy" else _DMY_FORMATS
    for fmt in formats:
        try:
            return datetime.strptime(combined, fmt).isoformat(timespec="minutes"), ambiguous
        except ValueError:
            continue
    return combined, ambiguous


def _date_order(date: str) -> tuple[str, bool]:
    first_s, second_s, _year = date.split("/")
    first, second = int(first_s), int(second_s)
    if first > 12:
        return "dmy", False
    if second > 12:
        return "mdy", False
    return "dmy", True
