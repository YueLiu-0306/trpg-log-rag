"""Data cleaner: filters and normalizes raw log entries.

Responsibilities:
1. Remove pure OOC messages (keep them flagged but filterable)
2. Remove pure system noise (round markers, separator lines)
3. Normalize speaker names
4. Attach dice results to their parent action messages
"""

import re
from typing import List

from src.models import LogEntry, RawType


# Patterns for noise system messages
_NOISE_PATTERNS = [
    re.compile(r"^={3,}.*={3,}$"),              # ===== 第X轮 =====
    re.compile(r"^【.*轮.*】$"),                  # 【第3轮】
    re.compile(r"^---+$"),                        # ----
    re.compile(r"^(日志开始|日志结束|团 log)", re.IGNORECASE),
    re.compile(r"^欢迎.*加入"),                    # 欢迎XX加入群
]

# OOC detection
_OOC_ONLY_RE = re.compile(
    r"^[（(].*?(?:OOC|ooc|场外|吐槽|备注).*[)）]$"
)


def clean_entries(entries: List[LogEntry], keep_ooc: bool = False) -> List[LogEntry]:
    """Clean a list of LogEntry objects.

    Args:
        entries: Raw parsed entries.
        keep_ooc: If True, keep OOC entries but mark them.
                  If False, filter out pure OOC entries entirely.

    Returns:
        Cleaned list of LogEntry objects.
    """
    cleaned: List[LogEntry] = []

    for entry in entries:
        # 1. Skip pure noise system messages
        if _is_noise(entry):
            continue

        # 2. Handle OOC — filter if not keeping
        if entry.is_ooc:
            if not keep_ooc:
                continue

        # 3. Normalize speaker name
        entry.speaker = _normalize_speaker(entry.speaker)

        # 4. Skip empty content after stripping
        if not entry.content.strip():
            continue

        cleaned.append(entry)

    # 5. Post-process: bind dice results to preceding action messages
    cleaned = _bind_dice_to_actions(cleaned)

    return cleaned


def _is_noise(entry: LogEntry) -> bool:
    """Check if an entry is pure noise that should be removed."""
    content = entry.content.strip()
    if not content:
        return True

    for pattern in _NOISE_PATTERNS:
        if pattern.search(content):
            return True

    return False


def _normalize_speaker(speaker: str) -> str:
    """Normalize speaker names."""
    # Strip QQ numbers: "GM(123456)" → "GM"
    speaker = re.sub(r"\(\d+\)", "", speaker).strip()
    # Normalize common aliases
    aliases = {
        "kp": "KP",
        "gm": "GM",
        "dm": "DM",
        "系统": "系统",
        "海豹骰": "系统",
        "SeaDice": "系统",
    }
    return aliases.get(speaker.lower(), speaker)


def _bind_dice_to_actions(entries: List[LogEntry]) -> List[LogEntry]:
    """Bind dice roll results to their preceding action message.

    In TRPG logs, a player says "I check the door" and then
    the system rolls dice. We want the dice result attached
    to the action message, not floating as a separate entry.

    Strategy: if a dice_roll entry follows a message entry by
    the same speaker (or a system dice entry follows any message),
    merge the dice result into the preceding entry's metadata.
    """
    if len(entries) < 2:
        return entries

    result: List[LogEntry] = []

    for i, entry in enumerate(entries):
        if entry.raw_type == RawType.DICE_ROLL.value and result:
            # Find the last non-dice entry
            prev = result[-1]
            if prev.raw_type in (RawType.MESSAGE.value, RawType.NARRATIVE.value):
                # Bind dice to previous entry
                if not prev.metadata:
                    prev.metadata = {}
                prev.metadata["dice_result"] = entry.dice_result
                prev.metadata["dice_text"] = entry.content
                # Append dice info to previous content
                dice_info = f" [{entry.content}]"
                prev.content += dice_info
                # Skip this dice entry (it's been merged)
                continue

        result.append(entry)

    return result
