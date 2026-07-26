"""Parser for Seal Dice (海豹骰) exported logs.

Seal Dice exports come in various formats depending on version and platform.
The most common formats:

1. QQ group chat export (.txt):
    2024-01-15 19:00:00 GM(123456)
    你们来到了一座古老的宅邸前。

2. Seal Dice JSON export:
    {
        "messages": [
            {"time": "2024-01-15 19:00:00", "sender": "GM", "content": "..."},
            ...
        ]
    }

3. Seal Dice log with dice rolls inline:
    2024-01-15 19:01:00 系统
    警长 进行了 侦查检定 1d100=45/60 成功

This parser handles all three formats with automatic detection.
"""

import json
import re
from typing import List

from src.models import LogEntry, RawType


# Format 1: "YYYY-MM-DD HH:MM:SS SenderName(QQ号)" followed by content on next line(s)
_SEAL_TXT_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+(.+?)(?:\(\d+\))?$"
)

# Format 2: Seal Dice JSON export
_SEAL_JSON_KEYS = {"messages", "logs", "data"}

# Dice patterns
_DICE_PATTERN = re.compile(
    r"(\S+)\s*进行了\s*(\S+?)\s*(\d+d\d+|\d+d%)\s*=\s*(\d+)(?:/(\d+))?\s*(成功|失败|大成功|大失败|极难成功|困难成功|常规成功)?"
)
_OOC_PATTERN = re.compile(r"[（(].*?(?:OOC|ooc|场外).*?[)）]")


def parse_seal_log(filepath: str, session_id: int = 1) -> List[LogEntry]:
    """Parse a Seal Dice exported log file.

    Auto-detects whether the file is JSON or plain text format.

    Args:
        filepath: Path to the seal dice log file.
        session_id: Session number.

    Returns:
        List of LogEntry objects.
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    # Try JSON first
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            for key in _SEAL_JSON_KEYS:
                if key in data:
                    return _parse_seal_json(data[key], session_id)
        if isinstance(data, list):
            return _parse_seal_json(data, session_id)
    except (json.JSONDecodeError, UnicodeDecodeError):
        pass

    # Fall back to text format
    return _parse_seal_text(filepath, session_id)


def _parse_seal_json(messages: list, session_id: int) -> List[LogEntry]:
    """Parse Seal Dice JSON export format."""
    entries: List[LogEntry] = []

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue

        sender = msg.get("sender", msg.get("speaker", msg.get("name", "未知")))
        text = msg.get("content", msg.get("text", msg.get("message", "")))
        time_str = msg.get("time", msg.get("timestamp", str(i)))

        # Detect dice roll
        dice_match = _DICE_PATTERN.search(text)
        is_ooc = bool(_OOC_PATTERN.search(text))
        is_system = sender in ("系统", "system", "海豹骰", "SealDice")

        if dice_match:
            raw_type = RawType.DICE_ROLL.value
            dice_result = {
                "dice": dice_match.group(3),
                "result": int(dice_match.group(4)),
                "target": int(dice_match.group(5)) if dice_match.group(5) else None,
                "outcome": dice_match.group(6) or "",
            }
        elif is_system:
            raw_type = RawType.SYSTEM.value
            dice_result = None
        elif sender.upper() in ("GM", "DM", "KP"):
            raw_type = RawType.NARRATIVE.value
            dice_result = None
        else:
            raw_type = RawType.MESSAGE.value
            dice_result = None

        entries.append(LogEntry(
            timestamp=str(time_str),
            speaker=str(sender),
            content=text,
            raw_type=raw_type,
            dice_result=dice_result,
            is_ooc=is_ooc,
            session_id=session_id,
        ))

    return entries


def _parse_seal_text(filepath: str, session_id: int) -> List[LogEntry]:
    """Parse Seal Dice text export format.

    Format:
        YYYY-MM-DD HH:MM:SS SenderName
        Message content (may span multiple lines)

        YYYY-MM-DD HH:MM:SS SenderName
        ...
    """
    entries: List[LogEntry] = []

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    current_entry: LogEntry | None = None
    content_lines: List[str] = []

    for line in lines:
        line = line.rstrip("\n").rstrip("\r")
        match = _SEAL_TXT_RE.match(line)

        if match:
            # Save previous entry
            if current_entry:
                current_entry.content = "\n".join(content_lines).strip()
                entries.append(current_entry)

            timestamp = match.group(1).strip()
            speaker = match.group(2).strip()
            content_lines = []

            # Determine type
            is_system = speaker in ("系统", "system", "海豹骰")
            if is_system:
                raw_type = RawType.SYSTEM.value
            elif speaker.upper() in ("GM", "DM", "KP"):
                raw_type = RawType.NARRATIVE.value
            else:
                raw_type = RawType.MESSAGE.value

            current_entry = LogEntry(
                timestamp=timestamp,
                speaker=speaker,
                content="",
                raw_type=raw_type,
                session_id=session_id,
            )
        else:
            if line.strip():
                content_lines.append(line.strip())

    # Save last entry
    if current_entry:
        current_entry.content = "\n".join(content_lines).strip()
        if not current_entry.content:
            current_entry.content = "(空消息)"

        # Post-process: check for dice in content
        dice_match = _DICE_PATTERN.search(current_entry.content)
        if dice_match:
            current_entry.raw_type = RawType.DICE_ROLL.value
            current_entry.dice_result = {
                "dice": dice_match.group(3),
                "result": int(dice_match.group(4)),
                "target": int(dice_match.group(5)) if dice_match.group(5) else None,
                "outcome": dice_match.group(6) or "",
            }

        # Check OOC
        if _OOC_PATTERN.search(current_entry.content):
            current_entry.is_ooc = True

        entries.append(current_entry)

    return entries
