from __future__ import annotations

import os
import re
import shutil
import subprocess
import wave
from pathlib import Path
from urllib.parse import urlparse

import httpx
import imageio_ffmpeg
from yt_dlp import YoutubeDL

from .models import ClipWindow, SilenceInterval
from .searcher import DEFAULT_HEADERS

DIRECT_AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus")


def get_ffmpeg_exe() -> str:
    """Return path to ffmpeg executable (system or bundled via imageio-ffmpeg)."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def is_direct_audio_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return path.endswith(DIRECT_AUDIO_EXTS)


def get_wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate else 0.0


def download_audio_and_subs(
    url: str,
    work_dir: Path,
    cookies_from_browser: str | None = None,
) -> tuple[Path, str, str, list[Path]]:
    """Download best audio (and subtitles if available) from URL.

    Returns (raw_audio_path, title, platform, subtitle_paths).
    """
    work_dir.mkdir(parents=True, exist_ok=True)

    if is_direct_audio_url(url):
        ext = Path(urlparse(url).path).suffix or ".mp3"
        dest = work_dir / f"source{ext}"
        with httpx.Client(headers=DEFAULT_HEADERS, timeout=60.0, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        title = Path(urlparse(url).path).stem or "direct_audio"
        return dest, title, "direct", []

    outtmpl = str(work_dir / "source.%(ext)s")
    ydl_opts: dict = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "writesubtitles": False,
        "writeautomaticsub": False,
    }
    if cookies_from_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)

    with YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(url, download=True)
        except Exception:
            # Fallback: extract format URLs and stream best audio via httpx
            # (handles CDN nodes like Bilibili HTTP 567 on urllib).
            info = ydl.extract_info(url, download=False)
            if isinstance(info, dict) and info.get("entries"):
                info = info["entries"][0]
            formats = (info or {}).get("formats") or []
            audio_fmts = [
                f for f in formats
                if f.get("url") and f.get("acodec") not in (None, "none")
            ]
            audio_fmts.sort(
                key=lambda f: (
                    1 if "akamaized" in (f.get("url") or "") else 0,
                    1 if f.get("vcodec") in (None, "none") else 0,
                    f.get("abr") or f.get("tbr") or 0,
                ),
                reverse=True,
            )
            downloaded = False
            for fmt in audio_fmts:
                hdrs = dict(DEFAULT_HEADERS)
                hdrs.update(fmt.get("http_headers") or {})
                ext = fmt.get("ext") or "m4a"
                dest = work_dir / f"source.{ext}"
                try:
                    with httpx.Client(headers=hdrs, timeout=60.0, follow_redirects=True) as client:
                        with client.stream("GET", fmt["url"]) as resp:
                            if resp.status_code >= 400:
                                continue
                            with dest.open("wb") as fp:
                                for chunk in resp.iter_bytes(65536):
                                    fp.write(chunk)
                    if dest.stat().st_size > 1024:
                        downloaded = True
                        break
                except Exception:
                    continue
            if not downloaded:
                raise

    title = (info or {}).get("title") or "downloaded_audio"
    extractor = ((info or {}).get("extractor_key") or "video").lower()
    if "bilibili" in extractor:
        platform = "bilibili"
    elif "youtube" in extractor:
        platform = "youtube"
    else:
        platform = extractor

    any_candidates = sorted(
        p
        for p in work_dir.glob("source.*")
        if p.suffix.lower() not in (".vtt", ".srt", ".ass", ".part", ".ytdl")
    )
    if not any_candidates:
        raise FileNotFoundError(f"yt-dlp did not produce an audio/video file in {work_dir}")
    audio_path = any_candidates[0]

    sub_paths = sorted(
        p for p in work_dir.glob("source*.*") if p.suffix.lower() in (".srt", ".vtt", ".ass")
    )
    return audio_path, title, platform, sub_paths


def normalize_to_pcm_wav(input_path: Path, output_wav: Path, sample_rate: int = 24000) -> float:
    """Convert any audio file to mono 16-bit PCM WAV at target sample rate."""
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed:\n{proc.stderr[-800:]}")
    return get_wav_duration(output_wav)


def detect_silences(
    wav_path: Path,
    noise_db: str = "-34dB",
    min_silence_sec: float = 0.35,
) -> list[SilenceInterval]:
    """Run ffmpeg silencedetect and return SilenceInterval list."""
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-i",
        str(wav_path),
        "-af",
        f"silencedetect=noise={noise_db}:d={min_silence_sec}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stderr = proc.stderr

    silences: list[SilenceInterval] = []
    cur_start: float | None = None
    for line in stderr.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_start:
            cur_start = float(m_start.group(1))
            continue
        m_end = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m_end and cur_start is not None:
            silences.append(SilenceInterval(start=cur_start, end=float(m_end.group(1))))
            cur_start = None

    if cur_start is not None:
        dur = get_wav_duration(wav_path)
        if dur > cur_start:
            silences.append(SilenceInterval(start=cur_start, end=dur))

    return silences


def _speech_segments(duration: float, silences: list[SilenceInterval]) -> list[tuple[float, float]]:
    segs: list[tuple[float, float]] = []
    cursor = 0.0
    for s in sorted(silences, key=lambda x: x.start):
        if s.start > cursor + 0.05:
            segs.append((cursor, s.start))
        cursor = max(cursor, s.end)
    if duration > cursor + 0.05:
        segs.append((cursor, duration))
    return segs


def _speech_seconds_in_range(
    speech_segs: list[tuple[float, float]],
    start: float,
    end: float,
) -> float:
    total = 0.0
    for s0, s1 in speech_segs:
        ov = min(end, s1) - max(start, s0)
        if ov > 0:
            total += ov
    return total


def select_best_window(
    duration: float,
    silences: list[SilenceInterval],
    min_sec: float = 12.0,
    max_sec: float = 24.0,
    prefer_sec: float = 18.0,
) -> ClipWindow:
    """Pick the cleanest contiguous speech window within [min_sec, max_sec].

    Anchors candidate start/end boundaries on natural speech segment edges so
    sentences are not cut mid-word whenever possible.
    """
    speech_segs = _speech_segments(duration, silences)
    if not speech_segs:
        end = min(duration, max_sec)
        return ClipWindow(start=0.0, end=end, speech_ratio=0.0, speech_seconds=0.0)

    # If the whole audio is already <= max_sec, trim leading/trailing silence.
    if duration <= max_sec:
        s0 = max(0.0, speech_segs[0][0] - 0.15)
        e0 = min(duration, speech_segs[-1][1] + 0.15)
        if e0 - s0 <= max_sec:
            sp = _speech_seconds_in_range(speech_segs, s0, e0)
            dur = max(0.01, e0 - s0)
            return ClipWindow(start=s0, end=e0, speech_ratio=round(sp / dur, 3), speech_seconds=round(sp, 2))

    # Candidate start points: start of each speech segment (padded slightly before speech)
    best: ClipWindow | None = None
    best_score = -1.0

    for i, (seg_start, _) in enumerate(speech_segs):
        win_start = max(0.0, seg_start - 0.12)
        # Try ending at each subsequent speech segment end within [min_sec, max_sec]
        candidate_ends: list[float] = []
        for j in range(i, len(speech_segs)):
            cand_end = min(duration, speech_segs[j][1] + 0.12)
            span = cand_end - win_start
            if span > max_sec:
                # Also consider capping cleanly at win_start + prefer_sec or max_sec
                if j > i and (speech_segs[j - 1][1] + 0.12 - win_start) < min_sec:
                    candidate_ends.append(min(duration, win_start + min(max_sec, prefer_sec)))
                break
            if span >= min_sec:
                candidate_ends.append(cand_end)

        if not candidate_ends and (duration - win_start) >= min_sec:
            candidate_ends.append(min(duration, win_start + prefer_sec))

        for win_end in candidate_ends:
            span = win_end - win_start
            if span <= 0:
                continue
            sp = _speech_seconds_in_range(speech_segs, win_start, win_end)
            ratio = sp / span
            # Prefer high speech ratio and length near prefer_sec
            length_bonus = 1.0 - abs(span - prefer_sec) / max(max_sec, 1.0) * 0.25
            score = ratio * 0.8 + length_bonus * 0.2
            if score > best_score:
                best_score = score
                best = ClipWindow(
                    start=round(win_start, 2),
                    end=round(win_end, 2),
                    speech_ratio=round(ratio, 3),
                    speech_seconds=round(sp, 2),
                )

    if best is None:
        # Fallback sliding window
        win_start = max(0.0, speech_segs[0][0] - 0.1)
        win_end = min(duration, win_start + min(max_sec, prefer_sec))
        sp = _speech_seconds_in_range(speech_segs, win_start, win_end)
        dur = max(0.01, win_end - win_start)
        best = ClipWindow(
            start=round(win_start, 2),
            end=round(win_end, 2),
            speech_ratio=round(sp / dur, 3),
            speech_seconds=round(sp, 2),
        )

    return best


def export_clean_clip(
    input_wav: Path,
    output_wav: Path,
    start_sec: float,
    end_sec: float,
    sample_rate: int = 24000,
) -> float:
    """Slice [start_sec, end_sec], apply gentle highpass + loudness norm, write PCM WAV."""
    ffmpeg = get_ffmpeg_exe()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, end_sec - start_sec)
    fade_out_start = max(0.0, dur - 0.02)

    af = (
        f"highpass=f=70,"
        f"loudnorm=I=-16:TP=-1.5:LRA=11,"
        f"afade=t=in:st=0:d=0.01,"
        f"afade=t=out:st={fade_out_start:.3f}:d=0.02"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-to",
        f"{end_sec:.3f}",
        "-i",
        str(input_wav),
        "-af",
        af,
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg clip export failed:\n{proc.stderr[-800:]}")
    return get_wav_duration(output_wav)
