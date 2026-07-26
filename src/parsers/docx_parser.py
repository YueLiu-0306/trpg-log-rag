# -*- coding: utf-8 -*-
"""Parser for TRPG logs in Word document (.docx) table format.

Many TRPG groups use Word tables to record sessions:
- Column 1: Speaker name (character name or GM/KP)
- Column 2: Message content

Some logs also have seal-dice style dice results inline:
    <Speaker>的"技能"检定结果为: ... D100=5/65 ... (极难成功)
    d=65[D100]=65
    1d2=1
"""

import re
from typing import List

from src.models import LogEntry, RawType


# Dice patterns (seal dice style)
_DICE_RESULT_RE = re.compile(
    r"D100\s*=\s*(\d+)\s*/\s*(\d+)\s*(大成功|大失败|极难成功|困难成功|常规成功|成功|失败)?"
)
_DICE_INLINE_RE = re.compile(
    r"d\s*=\s*\d+\s*\[D100\]\s*=\s*(\d+)"
)
_DICE_SIMPLE_RE = re.compile(
    r"(\d+d\d+)\s*=\s*(\d+)"
)
_CHECK_RE = re.compile(
    r'<(.+?)>\s*的\s*"(.+?)"\s*检定结果'
)


def parse_docx_log(filepath: str, session_id: int = 1) -> List[LogEntry]:
    """Parse a TRPG log from a .docx file with table format.

    Args:
        filepath: Path to the .docx file.
        session_id: Session number.

    Returns:
        List of LogEntry objects.
    """
    from docx import Document

    doc = Document(filepath)
    entries: List[LogEntry] = []

    for table in doc.tables:
        for row in table.rows:
            cells = row.cells
            if len(cells) < 2:
                continue

            speaker = cells[0].text.strip()
            content = cells[1].text.strip()

            if not speaker and not content:
                continue
            if not content:
                continue

            # Determine entry type
            raw_type, dice_result = _classify_entry(speaker, content)

            entry = LogEntry(
                timestamp=str(len(entries)),
                speaker=speaker,
                content=content,
                raw_type=raw_type,
                dice_result=dice_result,
                is_ooc=_detect_ooc(content, speaker),
                session_id=session_id,
            )
            entries.append(entry)

    return entries


def _classify_entry(speaker: str, content: str):
    """Classify entry type and extract dice result if present.

    Returns (raw_type, dice_result_or_None).
    """
    # Check for dice roll
    dice_match = _DICE_RESULT_RE.search(content)
    inline_match = _DICE_INLINE_RE.search(content)
    simple_match = _DICE_SIMPLE_RE.search(content)
    check_match = _CHECK_RE.search(content)

    if dice_match:
        result = int(dice_match.group(1))
        target = int(dice_match.group(2))
        outcome = dice_match.group(3) or ""
        return RawType.DICE_ROLL.value, {
            "dice": "D100",
            "result": result,
            "target": target,
            "outcome": outcome,
        }

    if inline_match:
        result = int(inline_match.group(1))
        return RawType.DICE_ROLL.value, {
            "dice": "D100",
            "result": result,
            "target": None,
            "outcome": "",
        }

    if simple_match and not check_match:
        return RawType.DICE_ROLL.value, {
            "dice": simple_match.group(1),
            "result": int(simple_match.group(2)),
            "target": None,
            "outcome": "",
        }

    # Check for OOC
    if _detect_ooc(content, speaker):
        return RawType.MESSAGE.value, None

    # Check if system/GM/KP
    spk_lower = speaker.lower()
    if spk_lower in ("系统", "system", "海豹骰") or "sealdice" in spk_lower:
        return RawType.SYSTEM.value, None
    if spk_lower in ("kp", "gm", "dm", "不是kp", "不是kp"):
        return RawType.NARRATIVE.value, None
    if spk_lower in ("kp", "gm", "dm") or "kp" in spk_lower or speaker.lower().startswith("不是kp"):
        return RawType.NARRATIVE.value, None

    return RawType.MESSAGE.value, None


def _detect_ooc(content: str, speaker: str) -> bool:
    """Detect OOC messages."""
    ooc_patterns = [
        re.compile(r"[（(].*?(?:OOC|ooc|场外|吐槽|备注|投骰).*?[)）]"),
        re.compile(r"^\(OOC\)"),
        re.compile(r"^（OOC）"),
    ]
    for p in ooc_patterns:
        if p.search(content) or p.search(speaker):
            return True
    return False
