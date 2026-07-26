"""Chunker: splits cleaned log entries into semantic chunks.

Chunking strategy for TRPG logs:
1. Detect scene boundaries (GM scene descriptions, explicit markers)
2. Within scenes, detect round boundaries (combat rounds, dialogue exchanges)
3. Group entries into chunks of reasonable size (50-500 chars per chunk)
4. Attach metadata: scene, round, participants, event_type, timestamps

Natural boundaries in TRPG:
- Scene switch: GM describes a new location or time skip
- Combat round: "第X轮" markers or initiative rolls
- Long rest: "长休/短休" markers
- Time skip: "数日后", "第二天" etc.
"""

import re
from typing import List, Optional

from src.models import LogEntry, Chunk, EventType, RawType


# Scene boundary detection — conservative patterns to avoid
# false positives on narrative descriptions
_SCENE_SWITCH_PATTERNS = [
    re.compile(r"场景[切转换]|【场景"),          # Explicit scene markers
    re.compile(r"你们(来到了|进入了|离开了|回到了)"),  # Explicit location change
    re.compile(r"^(数日|几天|第二天|当晚|次日|数月)后"), # Time skip at start of line
]

# Combat round detection
_COMBAT_ROUND_RE = re.compile(r"第[一二三四五六七八九十\d]+轮|先攻|initiative", re.IGNORECASE)

# Long rest detection
_REST_RE = re.compile(r"长休|短休|休息")

# Event type heuristics
_COMBAT_KEYWORDS = {"攻击", "闪避", "还击", "伤害", "护甲", "生命值", "HP", "先攻", "回合"}
_CHECK_KEYWORDS = {"检定", "判定", "骰", "1d100", "1d20", "技能", "属性"}
_EXPLORATION_KEYWORDS = {"调查", "搜索", "观察", "检查", "侦查", "聆听"}


def chunk_entries(entries: List[LogEntry]) -> List[Chunk]:
    """Split cleaned log entries into semantic chunks.

    Args:
        entries: Cleaned LogEntry list.

    Returns:
        List of Chunk objects with full metadata.
    """
    if not entries:
        return []

    chunks: List[Chunk] = []
    current_entries: List[LogEntry] = []
    current_scene = "开场"
    current_round: Optional[int] = None
    chunk_idx = 0

    for entry in entries:
        # Detect scene switch
        new_scene = _detect_scene_switch(entry, current_scene)
        if new_scene:
            # Flush current chunk
            if current_entries:
                chunk = _build_chunk(current_entries, chunk_idx, current_scene, current_round)
                if chunk:
                    chunks.append(chunk)
                    chunk_idx += 1
            current_entries = []
            current_scene = new_scene
            current_round = None

        # Detect combat round — this takes priority over scene switch
        # because round markers (===== 第X轮 =====) may be embedded in content
        round_match = _COMBAT_ROUND_RE.search(entry.content)
        if round_match:
            round_num = _extract_round_num(round_match.group())
            if round_num and round_num != current_round:
                # New round — flush and start new chunk
                if current_entries:
                    chunk = _build_chunk(current_entries, chunk_idx, current_scene, current_round)
                    if chunk:
                        chunks.append(chunk)
                        chunk_idx += 1
                current_entries = []
                current_round = round_num
                # Set scene to combat if not already in a combat scene
                if '战斗' not in current_scene and '地下' not in current_scene:
                    current_scene = f"战斗-第{round_num}轮"
                continue  # Skip scene switch check for this entry

        # Detect long rest
        if _REST_RE.search(entry.content):
            if current_entries:
                chunk = _build_chunk(current_entries, chunk_idx, current_scene, current_round)
                if chunk:
                    chunks.append(chunk)
                    chunk_idx += 1
            current_entries = []
            current_round = None

        current_entries.append(entry)

    # Flush final chunk
    if current_entries:
        chunk = _build_chunk(current_entries, chunk_idx, current_scene, current_round)
        if chunk:
            chunks.append(chunk)

    return chunks


def _detect_scene_switch(entry: LogEntry, current_scene: str) -> Optional[str]:
    """Check if this entry marks a scene switch. Returns new scene name or None."""
    if entry.raw_type != RawType.NARRATIVE.value and entry.raw_type != RawType.SYSTEM.value:
        return None

    content = entry.content

    for pattern in _SCENE_SWITCH_PATTERNS:
        if pattern.search(content):
            # Try to extract scene name
            # e.g., "你们来到了古宅" → "古宅"
            loc_match = re.search(r"(?:来到|进入|离开|回到)([了过]?)\s*(.+?)(?:[，。,.]|$)", content)
            if loc_match:
                return loc_match.group(2).strip()[:20]
            return content[:20].strip()

    return None


def _extract_round_num(text: str) -> Optional[int]:
    """Extract round number from text like '第3轮' or '第三轮'."""
    num_match = re.search(r"\d+", text)
    if num_match:
        return int(num_match.group())

    cn_nums = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
               "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    for cn, num in cn_nums.items():
        if cn in text:
            return num

    return None


def _detect_event_type(entries: List[LogEntry]) -> str:
    """Determine the dominant event type for a group of entries."""
    all_text = " ".join(e.content for e in entries)

    if any(kw in all_text for kw in _COMBAT_KEYWORDS):
        return EventType.COMBAT.value
    if any(kw in all_text for kw in _CHECK_KEYWORDS):
        return EventType.CHECK.value
    if any(kw in all_text for kw in _EXPLORATION_KEYWORDS):
        return EventType.EXPLORATION.value
    if sum(1 for e in entries if e.raw_type == RawType.MESSAGE.value) > len(entries) * 0.5:
        return EventType.DIALOGUE.value

    return EventType.NARRATIVE.value


def _extract_participants(entries: List[LogEntry]) -> List[str]:
    """Extract unique participant names (excluding system/GM)."""
    participants = set()
    system_names = {"系统", "GM", "DM", "KP"}
    for entry in entries:
        if entry.speaker not in system_names and not entry.is_ooc:
            participants.add(entry.speaker)
    return sorted(participants)


def _detect_hidden(entries: List[LogEntry]) -> bool:
    """Check if any entry contains hidden information (暗骰)."""
    for entry in entries:
        if "暗骰" in entry.content or "hidden" in entry.content.lower():
            return True
        if entry.metadata.get("is_hidden"):
            return True
    return False


def _build_chunk(
    entries: List[LogEntry],
    idx: int,
    scene: str,
    round_num: Optional[int],
) -> Optional[Chunk]:
    """Build a Chunk from a list of LogEntry objects."""
    if not entries:
        return None

    session_id = entries[0].session_id
    text_parts = []
    for entry in entries:
        if entry.raw_type == RawType.SYSTEM.value and not entry.dice_result:
            # Include system messages but mark them
            text_parts.append(f"[系统] {entry.content}")
        else:
            prefix = entry.speaker
            text_parts.append(f"{prefix}: {entry.content}")

    text = "\n".join(text_parts)

    return Chunk(
        chunk_id=f"sess{session_id}-chunk{idx}",
        text=text,
        session_id=session_id,
        scene=scene,
        round_num=round_num,
        participants=_extract_participants(entries),
        event_type=_detect_event_type(entries),
        is_hidden=_detect_hidden(entries),
        timestamp_start=entries[0].timestamp,
        timestamp_end=entries[-1].timestamp,
    )
