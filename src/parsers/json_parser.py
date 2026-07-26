"""Parser for JSON-format TRPG logs.

Expected JSON format (a list of message objects):
    [
        {
            "timestamp": "19:00",
            "speaker": "GM",
            "content": "你们来到了一座古老的宅邸前。",
            "type": "narrative"
        },
        {
            "timestamp": "19:01",
            "speaker": "警长",
            "content": "我要检查门锁。",
            "type": "message"
        },
        {
            "timestamp": "19:01",
            "speaker": "系统",
            "content": "警长进行了侦查检定 1d100=45/60 成功",
            "type": "dice_roll",
            "dice": {"dice": "1d100", "result": 45, "target": 60, "outcome": "成功"}
        }
    ]

Missing fields are filled with defaults.
"""

import json
from typing import List

from src.models import LogEntry, RawType
from src.utils.encoding import read_file_text


def parse_json_log(filepath: str, session_id: int = 1) -> List[LogEntry]:
    """Parse a JSON TRPG log file into LogEntry list.

    Args:
        filepath: Path to the JSON log file.
        session_id: Session number for this log.

    Returns:
        List of LogEntry objects.
    """
    content = read_file_text(filepath)
    data = json.loads(content)

    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array, got {type(data).__name__}")

    entries: List[LogEntry] = []

    for i, item in enumerate(data):
        if not isinstance(item, dict):
            continue

        raw_type_str = item.get("type", "message")
        # Normalize type
        type_map = {
            "message": RawType.MESSAGE,
            "narrative": RawType.NARRATIVE,
            "system": RawType.SYSTEM,
            "dice_roll": RawType.DICE_ROLL,
            "dice": RawType.DICE_ROLL,
        }
        raw_type = type_map.get(raw_type_str, RawType.MESSAGE).value

        entry = LogEntry(
            timestamp=item.get("timestamp", str(i)),
            speaker=item.get("speaker", "未知"),
            content=item.get("content", ""),
            raw_type=raw_type,
            dice_result=item.get("dice"),
            is_ooc=item.get("is_ooc", False),
            session_id=session_id,
            metadata=item.get("metadata", {}),
        )
        entries.append(entry)

    return entries
