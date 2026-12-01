from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SearchResult:
    platform: str  # "youtube" | "bilibili" | "agency" | "direct"
    title: str
    url: str
    duration: float | None = None
    channel: str = ""
    view_count: int | None = None
    score: float = 0.0
    reason: str = ""
    thumbnail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SilenceInterval:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class ClipWindow:
    start: float
    end: float
    speech_ratio: float
    speech_seconds: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class PreparedClip:
    label: str  # e.g. "clip_30_75s" or "sweetspot_12s"
    wav_path: str
    txt_path: str
    srt_path: str
    duration: float
    start_sec: float
    end_sec: float
    speech_ratio: float
    language: str
    transcript: str
    subtitle_hint: str = ""


@dataclass
class PreparedSample:
    name: str
    source_url: str
    source_title: str
    platform: str
    raw_duration: float
    output_dir: str
    clips: list[PreparedClip] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
