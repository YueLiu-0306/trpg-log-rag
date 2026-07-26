"""Core data models for TRPG Log RAG."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class EventType(Enum):
    """Type of event in a TRPG session."""
    NARRATIVE = "narrative"      # GM 描述 / 剧情推进
    COMBAT = "combat"            # 战斗轮
    EXPLORATION = "exploration"  # 探索 / 调查
    DIALOGUE = "dialogue"        # 角色对话
    CHECK = "check"              # 属性检定 / 技能检定


class RawType(Enum):
    """Raw message type from the original log."""
    MESSAGE = "message"        # 玩家/GM 发言
    NARRATIVE = "narrative"    # GM 叙述
    SYSTEM = "system"          # 系统消息
    DICE_ROLL = "dice_roll"    # 骰点结果


@dataclass
class LogEntry:
    """A single entry from a TRPG log, the universal intermediate representation.

    All parser formats (text, JSON, seal-dice export) are converted
    into LogEntry lists before further processing.
    """
    timestamp: str                    # 原始时间戳或序号
    speaker: str                      # 说话人（角色名 / GM / 系统）
    content: str                      # 消息内容
    raw_type: str                     # RawType 值
    dice_result: Optional[dict] = None  # {"dice": "1d100", "result": 45, "target": 60, "success": True}
    metadata: dict = field(default_factory=dict)
    is_ooc: bool = False              # 是否 OOC（Out of Character）
    session_id: int = 1               # 第几次团

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "speaker": self.speaker,
            "content": self.content,
            "raw_type": self.raw_type,
            "dice_result": self.dice_result,
            "metadata": self.metadata,
            "is_ooc": self.is_ooc,
            "session_id": self.session_id,
        }


@dataclass
class Chunk:
    """A semantic chunk of TRPG log, produced by the chunker.

    Each chunk corresponds to a meaningful unit of play
    (a scene, a combat round, a dialogue exchange, etc.)
    """
    chunk_id: str                              # 唯一 ID
    text: str                                  # 拼接后的文本内容
    session_id: int                            # 第几次团
    scene: str                                 # 场景名
    round_num: Optional[int] = None            # 第几轮（战斗轮适用）
    participants: list = field(default_factory=list)  # 在场角色列表
    event_type: str = "narrative"              # EventType 值
    is_hidden: bool = False                    # 是否暗骰或隐藏信息
    timestamp_start: str = ""                  # 块内最早时间戳
    timestamp_end: str = ""                    # 块内最晚时间戳
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dict for Chroma metadata storage.

        Chroma metadata only supports str, int, float, bool —
        so lists are joined with commas.
        """
        return {
            "chunk_id": self.chunk_id,
            "session_id": self.session_id,
            "scene": self.scene,
            "round_num": self.round_num or 0,
            "participants": ",".join(self.participants),
            "event_type": self.event_type,
            "is_hidden": self.is_hidden,
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
        }

    def to_text_with_meta(self) -> str:
        """Format chunk as readable text with metadata header, for LLM context."""
        header = (
            f"[场景: {self.scene} | 类型: {self.event_type}"
            f" | 参与: {', '.join(self.participants)}]"
        )
        return f"{header}\n{self.text}"
