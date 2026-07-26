"""Parser for plain-text TRPG logs.

Expected format (one entry per line):
    [timestamp] Speaker: content
    [timestamp] Speaker: content

System / dice messages are also one-liners:
    [timestamp] 系统: ...
    [timestamp] (骰) Speaker: 1d100=45/60 成功

Lines without timestamp prefix are treated as continuation of the previous entry.

Example:
    [19:00] GM: 你们来到了一座古老的宅邸前，大门紧闭。
    [19:01] 警长: 我要检查门锁有没有被撬过的痕迹。
    [19:01] (骰) 系统: 警长进行了侦查检定 1d100=45/60 常规成功
    [19:02] GM: 门锁完好无损，但你注意到门缝下有暗红色的干涸液体。
"""

import re
from typing import List

from src.models import LogEntry, RawType
from src.utils.encoding import read_file_text


# Patterns
_TIMESTAMP_RE = re.compile(r"^\[(.+?)\]\s*(.*)")
_SPEAKER_RE = re.compile(r"^([^:]+):\s*(.*)")
_DICE_RE = re.compile(r"^\(骰\)\s*(.*)")
_DICE_RESULT_RE = re.compile(
    r"(\d+d\d+|\d+d%|d%)\s*=\s*(\d+)(?:/(\d+))?\s*(成功|失败|大成功|大失败|极难成功|困难成功|常规成功)?"
)
_OOC_RE = re.compile(r"[（(].*?(?:OOC|ooc|场外|吐槽).*?[)）]")
_SCENE_MARKER_RE = re.compile(
    r"={2,}|【场景[切转]|第[一二三四五六七八九十\d]+轮|长休|短休|场景[切转换]"
)
_SYSTEM_KEYWORDS = {"系统", "system", "System"}


def parse_text_log(filepath: str, session_id: int = 1) -> List[LogEntry]:
    """Parse a plain-text TRPG log file into LogEntry list.

    Args:
        filepath: Path to the text log file.
        session_id: Session number for this log.

    Returns:
        List of LogEntry objects.
    """
    entries: List[LogEntry] = []

    content = read_file_text(filepath)
    lines = content.splitlines()

    current_entry: LogEntry | None = None

    for line in lines:
        line = line.rstrip("\n").rstrip("\r")
        if not line.strip():
            continue

        # Try to match timestamp prefix
        ts_match = _TIMESTAMP_RE.match(line)
        if ts_match:
            # Save previous entry
            if current_entry:
                entries.append(current_entry)

            timestamp = ts_match.group(1).strip()
            rest = ts_match.group(2).strip()

            # Check for dice roll
            dice_match = _DICE_RE.match(rest)
            if dice_match:
                rest = dice_match.group(1)

            # Parse speaker and content
            spk_match = _SPEAKER_RE.match(rest)
            if spk_match:
                speaker = spk_match.group(1).strip()
                content = spk_match.group(2).strip()
            else:
                speaker = "系统"
                content = rest

            # Determine type — check both content and speaker for OOC
            is_ooc = bool(_OOC_RE.search(content)) or '(OOC)' in speaker or '（OOC）' in speaker or '(ooc)' in speaker
            is_dice = bool(dice_match) or bool(_DICE_RESULT_RE.search(content))
            is_system = speaker in _SYSTEM_KEYWORDS

            if is_dice:
                raw_type = RawType.DICE_ROLL.value
                dice_result = _parse_dice_result(content)
            elif is_system:
                raw_type = RawType.SYSTEM.value
            elif speaker.upper() in ("GM", "DM", "KP"):
                raw_type = RawType.NARRATIVE.value
            else:
                raw_type = RawType.MESSAGE.value

            current_entry = LogEntry(
                timestamp=timestamp,
                speaker=speaker,
                content=content,
                raw_type=raw_type,
                dice_result=dice_result if is_dice else None,
                is_ooc=is_ooc,
                session_id=session_id,
                metadata={"is_scene_marker": bool(_SCENE_MARKER_RE.search(content))},
            )
        else:
            # Continuation line — append to current entry
            if current_entry:
                current_entry.content += "\n" + line.strip()
            # else: skip orphan lines

    # Don't forget the last entry
    if current_entry:
        entries.append(current_entry)

    return entries


def _parse_dice_result(content: str) -> dict | None:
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
