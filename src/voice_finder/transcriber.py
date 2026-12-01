from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

from .audio import get_ffmpeg_exe

_MODEL_CACHE: dict[tuple[str, str], WhisperModel] = {}


def load_audio_16k(wav_path: Path) -> np.ndarray:
    """Decode WAV to 16kHz mono float32 numpy array via ffmpeg (bypasses PyAV version quirks)."""
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(wav_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-acodec",
        "pcm_f32le",
        "-ar",
        "16000",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def get_whisper_model(model_size: str = "small", compute_type: str = "int8") -> WhisperModel:
    key = (model_size, compute_type)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = WhisperModel(model_size, device="cpu", compute_type=compute_type)
    return _MODEL_CACHE[key]


def _format_srt_ts(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def transcribe_clip(
    wav_path: Path,
    language: str | None = "ja",
    model_size: str = "small",
) -> tuple[str, str, str]:
    """Transcribe a WAV clip accurately for VoiceStudio reference text.

    Returns (plain_text, srt_text, detected_language).
    """
    model = get_whisper_model(model_size=model_size)
    audio_array = load_audio_16k(wav_path)
    segments_iter, info = model.transcribe(
        audio_array,
        language=language,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 350},
        beam_size=5,
    )
    segments = list(segments_iter)
    detected_lang = info.language or (language or "unknown")

    lines: list[str] = []
    srt_blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        text = seg.text.strip()
        if not text:
            continue
        lines.append(text)
        srt_blocks.append(
            f"{idx}\n{_format_srt_ts(seg.start)} --> {_format_srt_ts(seg.end)}\n{text}\n"
        )

    joiner = "" if detected_lang in ("ja", "zh") else " "
    plain_text = joiner.join(lines).strip()
    srt_text = "\n".join(srt_blocks).strip() + ("\n" if srt_blocks else "")
    return plain_text, srt_text, detected_lang


def _parse_ts_seconds(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return 0.0


def extract_subtitle_hint(sub_paths: list[Path], start_sec: float, end_sec: float) -> str:
    """Extract subtitle text overlapping [start_sec, end_sec] if video had subtitles."""
    if not sub_paths:
        return ""
    # Prefer Japanese subtitles if available
    ordered = sorted(
        sub_paths,
        key=lambda p: (0 if ".ja." in p.name else (1 if ".zh" in p.name else 2), p.name),
    )
    sub_file = ordered[0]
    raw = sub_file.read_text(encoding="utf-8", errors="ignore")
    lines_out: list[str] = []
    time_re = re.compile(r"(\d{1,2}:?\d{2}:\d{2}[.,]\d{3})\s*-->\s*(\d{1,2}:?\d{2}:\d{2}[.,]\d{3})")

    blocks = re.split(r"\r?\n\r?\n+", raw)
    for block in blocks:
        m = time_re.search(block)
        if not m:
            continue
        t0 = _parse_ts_seconds(m.group(1))
        t1 = _parse_ts_seconds(m.group(2))
        if t1 < start_sec or t0 > end_sec:
            continue
        text_lines = [
            re.sub(r"<[^>]+>", "", ln).strip()
            for ln in block.splitlines()
            if not time_re.search(ln) and not ln.strip().isdigit() and not ln.strip().startswith("WEBVTT")
        ]
        cleaned = " ".join(ln for ln in text_lines if ln)
        if cleaned and (not lines_out or lines_out[-1] != cleaned):
            lines_out.append(cleaned)
    return " ".join(lines_out)
