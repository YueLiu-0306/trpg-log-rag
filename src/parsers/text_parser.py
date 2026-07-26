# -*- coding: utf-8 -*-
"""Parser for plain-text TRPG logs.

Supports three text formats:

1. Timestamp format:
    [19:00] GM: 你们来到了一座古老的宅邸前。
    [19:01] 警长: 我要检查门锁。

2. Tab-separated format (exported from Word/QQ):
    颜宇\t不容易口牙
    不是kp\t秋日的午后阳光暖洋洋地洒落...

3. Continuation lines (indented or starting with spaces):
    Lines without a speaker prefix are appended to the previous entry.
"""

import re
from typing import List, Optional

from src.models import LogEntry, RawType
from src.utils.encoding import read_file_text


# Patterns
_TIMESTAMP_RE = re.compile(r"^\[(.+?)\]\s*(.*)")
_SPEAKER_RE = re.compile(r"^([^:]+):\s*(.*)")
_DICE_RE = re.compile(r"^\(骰\)\s*(.*)")
_DICE_RESULT_RE = re.compile(
    r"(\d+d\d+|\d+d%|d%|D100)\s*=\s*(\d+)(?:/(\d+))?\s*(成功|失败|大成功|大失败|极难成功|困难成功|常规成功)?"
)
_OOC_RE = re.compile(r"[（(].*?(?:OOC|ooc|场外|吐槽|备注).*?[)）]")
_SCENE_MARKER_RE = re.compile(
    r"={2,}|【场景[切转]|第[一二三四五六七八九十\d]+轮|长休|短休|场景[切转换]"
)
_SYSTEM_KEYWORDS = {"系统", "system", "System"}
_NARRATIVE_SPEAKERS = {"GM", "gm", "DM", "dm", "KP", "kp", "不是kp"}


def parse_text_log(filepath: str, session_id: int = 1) -> List[LogEntry]:
    """Parse a plain-text TRPG log file into LogEntry list.

    Auto-detects format (timestamp or tab-separated).

    Args:
        filepath: Path to the text log file.
        session_id: Session number for this log.

    Returns:
        List of LogEntry objects.
    """
    content = read_file_text(filepath)
    lines = content.splitlines()

    if not lines:
        return []

    # Detect format: if any line starts with [timestamp], use timestamp parser
    # If any line has a tab, use tab-separated parser
    has_timestamp = any(_TIMESTAMP_RE.match(l) for l in lines[:20] if l.strip())
    has_tab = any("\t" in l for l in lines[:20] if l.strip())

    if has_timestamp:
        return _parse_timestamp_format(lines, session_id)
    elif has_tab:
        return _parse_tab_format(lines, session_id)
    else:
        # Fallback: try timestamp format anyway
        return _parse_timestamp_format(lines, session_id)


def _parse_timestamp_format(lines: List[str], session_id: int) -> List[LogEntry]:
    """Parse timestamp format: [time] Speaker: content"""
    entries: List[LogEntry] = []
    current_entry: Optional[LogEntry] = None

    for line in lines:
        line = line.rstrip("\n").rstrip("\r")
        if not line.strip():
            continue

        ts_match = _TIMESTAMP_RE.match(line)
        if ts_match:
            if current_entry:
                entries.append(current_entry)

            timestamp = ts_match.group(1).strip()
            rest = ts_match.group(2).strip()

            dice_match = _DICE_RE.match(rest)
            if dice_match:
                rest = dice_match.group(1)

            spk_match = _SPEAKER_RE.match(rest)
            if spk_match:
                speaker = spk_match.group(1).strip()
                content = spk_match.group(2).strip()
            else:
                speaker = "系统"
                content = rest

            is_ooc = bool(_OOC_RE.search(content)) or '(OOC)' in speaker or '（OOC）' in speaker
            is_dice = bool(dice_match) or bool(_DICE_RESULT_RE.search(content))

            raw_type, dice_result = _classify(speaker, content, is_dice)

            current_entry = LogEntry(
                timestamp=timestamp,
                speaker=speaker,
                content=content,
                raw_type=raw_type,
                dice_result=dice_result,
                is_ooc=is_ooc,
                session_id=session_id,
                metadata={"is_scene_marker": bool(_SCENE_MARKER_RE.search(content))},
            )
        else:
            if current_entry:
                current_entry.content += "\n" + line.strip()

    if current_entry:
        entries.append(current_entry)

    return entries


def _parse_tab_format(lines: List[str], session_id: int) -> List[LogEntry]:
    """Parse tab-separated format: Speaker\tContent

    Continuation lines (no tab, or tab-only with spaces) are appended
    to the previous entry.
    """
    entries: List[LogEntry] = []
    current_entry: Optional[LogEntry] = None
    line_idx = 0

    for line in lines:
        line = line.rstrip("\n").rstrip("\r")
        if not line.strip():
            continue

        if "\t" in line:
            parts = line.split("\t", 1)
            speaker = parts[0].strip()
            content = parts[1].strip() if len(parts) > 1 else ""

            # Skip empty entries
            if not speaker and not content:
                continue
            if not content:
                # Speaker with no content - might be a continuation marker
                continue

            # Save previous entry
            if current_entry:
                entries.append(current_entry)

            is_ooc = bool(_OOC_RE.search(content)) or '(OOC)' in speaker or '（OOC）' in speaker
            is_dice = bool(_DICE_RESULT_RE.search(content))

            raw_type, dice_result = _classify(speaker, content, is_dice)

            current_entry = LogEntry(
                timestamp=str(line_idx),
                speaker=speaker,
                content=content,
                raw_type=raw_type,
                dice_result=dice_result,
                is_ooc=is_ooc,
                session_id=session_id,
                metadata={"is_scene_marker": bool(_SCENE_MARKER_RE.search(content))},
            )
            line_idx += 1
        else:
            # Continuation line — append to current entry
            stripped = line.strip()
            if stripped and current_entry:
                current_entry.content += "\n" + stripped
            elif stripped and not current_entry:
                # Orphan line with no preceding entry — create a system entry
                current_entry = LogEntry(
                    timestamp=str(line_idx),
                    speaker="系统",
                    content=stripped,
                    raw_type=RawType.SYSTEM.value,
                    session_id=session_id,
                )
                line_idx += 1

    if current_entry:
        entries.append(current_entry)

    return entries


def _classify(speaker: str, content: str, is_dice: bool):
    """Classify entry type and extract dice result.

    Returns (raw_type, dice_result_or_None).
    """
    if is_dice:
        return RawType.DICE_ROLL.value, _parse_dice_result(content)

    if speaker in _SYSTEM_KEYWORDS or "sealdice" in speaker.lower():
        return RawType.SYSTEM.value, None

    if speaker in _NARRATIVE_SPEAKERS:
        return RawType.NARRATIVE.value, None

    return RawType.MESSAGE.value, None


def _parse_dice_result(content: str) -> Optional[dict]:
    """Extract dice roll information from content text."""
    match = _DICE_RESULT_RE.search(content)
    if not match:
        return None

    dice_expr = match.group(1)
    result = int(match.group(2))
    target = int(match.group(3)) if match.group(3) else None
    outcome = match.group(4) or ""

    return {
        "dice": dice_expr,
        "result": result,
        "target": target,
        "outcome": outcome,
    }
