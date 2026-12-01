from __future__ import annotations

import re
import shutil
import subprocess
import wave
from pathlib import Path
from urllib.parse import urlparse

import httpx
import imageio_ffmpeg
import numpy as np
from yt_dlp import YoutubeDL

from .models import ClipWindow, SilenceInterval
from .searcher import DEFAULT_HEADERS, resolve_proxy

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


def parse_timestamp(raw: str | float | int | None) -> float | None:
    """Parse seconds or 'mm:ss' / 'hh:mm:ss' timestamp string into float seconds."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    s = str(raw).strip()
    if not s:
        return None
    parts = s.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"无效时间格式: {raw!r}（请用秒数如 155 或 mm:ss 如 2:35）") from exc
    if len(nums) == 1:
        return max(0.0, nums[0])
    if len(nums) == 2:
        return max(0.0, nums[0] * 60.0 + nums[1])
    if len(nums) == 3:
        return max(0.0, nums[0] * 3600.0 + nums[1] * 60.0 + nums[2])
    raise ValueError(f"无效时间格式: {raw!r}")


def get_wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate else 0.0


def load_pcm_wav(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load a mono 16-bit PCM WAV file into float32 [-1, 1] array."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, sr


def download_audio_and_subs(
    url: str,
    work_dir: Path,
    cookies_from_browser: str | None = None,
    proxy: str | None = None,
) -> tuple[Path, str, str, list[Path]]:
    """Download best audio from URL (with httpx CDN fallback for Bilibili)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    eff_proxy = resolve_proxy(proxy)

    if is_direct_audio_url(url):
        ext = Path(urlparse(url).path).suffix or ".mp3"
        dest = work_dir / f"source{ext}"
        with httpx.Client(headers=DEFAULT_HEADERS, timeout=60.0, follow_redirects=True, proxy=eff_proxy) as client:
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
        "socket_timeout": 20,
    }
    if cookies_from_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)
    if eff_proxy and ("youtube.com" in url or "youtu.be" in url):
        ydl_opts["proxy"] = eff_proxy

    with YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(url, download=True)
        except Exception:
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


def _frame_rms_db(samples: np.ndarray, sr: int, hop_sec: float = 0.02, win_sec: float = 0.04) -> np.ndarray:
    hop = max(1, int(sr * hop_sec))
    win = max(hop, int(sr * win_sec))
    if len(samples) < win:
        rms = float(np.sqrt(np.mean(samples**2) + 1e-12))
        return np.array([20.0 * np.log10(rms + 1e-9)], dtype=np.float32)
    n_frames = 1 + (len(samples) - win) // hop
    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = samples[idx]
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    return (20.0 * np.log10(rms + 1e-9)).astype(np.float32)


def _adaptive_speech_runs(
    rms_db: np.ndarray,
    hop_sec: float = 0.02,
    min_gap_sec: float = 0.65,
    min_run_sec: float = 0.8,
) -> list[tuple[float, float]]:
    """Segment audio into continuous speech runs using an adaptive threshold.

    Relative thresholding catches pauses even when faint room tone or low BGM is present.
    """
    if len(rms_db) == 0:
        return []
    speech_lvl = float(np.percentile(rms_db, 88))
    floor_lvl = float(np.percentile(rms_db, 12))
    # Threshold sits below active speech, but above floor if dynamic range exists
    thresh = max(-42.0, min(speech_lvl - 14.0, (speech_lvl + floor_lvl) * 0.5 + 2.0))
    if speech_lvl - floor_lvl < 8.0:
        # Very compressed / BGM-heavy: use stricter relative cut
        thresh = speech_lvl - 8.5

    active = rms_db >= thresh
    min_gap_frames = max(1, int(round(min_gap_sec / hop_sec)))

    # Close tiny consonant/breath gaps <= min_gap_frames
    closed = active.copy()
    i = 0
    n = len(closed)
    while i < n:
        if not closed[i]:
            j = i
            while j < n and not closed[j]:
                j += 1
            if i > 0 and j < n and (j - i) < min_gap_frames:
                closed[i:j] = True
            i = j
        else:
            i += 1

    runs: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if closed[i]:
            j = i
            while j < n and closed[j]:
                j += 1
            t0 = i * hop_sec
            t1 = j * hop_sec
            if (t1 - t0) >= min_run_sec:
                runs.append((t0, t1))
            i = j
        else:
            i += 1
    return runs


def _estimate_f0_hz(frame: np.ndarray, sr: int) -> float | None:
    """Fast autocorrelation pitch estimate for voiced speech frames."""
    frame = frame - np.mean(frame)
    energy = float(np.dot(frame, frame))
    if energy < 1e-5:
        return None
    corr = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
    min_lag = max(1, int(sr / 480.0))
    max_lag = min(len(corr) - 1, int(sr / 70.0))
    if max_lag <= min_lag:
        return None
    seg = corr[min_lag:max_lag]
    peak_idx = int(np.argmax(seg))
    peak_val = float(seg[peak_idx])
    if peak_val / (corr[0] + 1e-12) < 0.45:
        return None
    return sr / float(min_lag + peak_idx)


def evaluate_window_quality(
    samples: np.ndarray,
    sr: int,
    rms_db: np.ndarray,
    runs: list[tuple[float, float]],
    start: float,
    end: float,
    hop_sec: float = 0.02,
    prefer_sec: float = 14.0,
) -> ClipWindow:
    """Score a candidate [start, end] clip on continuity, dryness (no-BGM), and single-speaker purity."""
    dur = max(0.01, end - start)
    s_idx = max(0, int(start * sr))
    e_idx = min(len(samples), int(end * sr))
    clip = samples[s_idx:e_idx]

    f0_idx = max(0, int(start / hop_sec))
    f1_idx = min(len(rms_db), max(f0_idx + 1, int(end / hop_sec)))
    win_rms = rms_db[f0_idx:f1_idx]

    # 1) Continuity & splice analysis from runs overlapping [start, end]
    overlapping: list[tuple[float, float]] = []
    for r0, r1 in runs:
        ov0, ov1 = max(start, r0), min(end, r1)
        if ov1 > ov0 + 0.1:
            overlapping.append((ov0, ov1))

    speech_sec = sum(b - a for a, b in overlapping)
    speech_ratio = min(1.0, speech_sec / dur)
    longest_run = max((b - a for a, b in overlapping), default=0.0)
    pause_count = max(0, len(overlapping) - 1)

    # Check spectral / background-floor splice jumps between consecutive 1s chunks
    splice_jumps = 0
    chunk_len = sr
    if len(clip) >= chunk_len * 2:
        prev_spec: np.ndarray | None = None
        for pos in range(0, len(clip) - chunk_len + 1, chunk_len):
            seg = clip[pos : pos + chunk_len]
            mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) + 1e-9
            freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
            # Coarse 8-band energy profile (normalized)
            bands = []
            for lo, hi in ((50, 150), (150, 350), (350, 700), (700, 1400), (1400, 2800), (2800, 5000), (5000, 8000)):
                m = (freqs >= lo) & (freqs < hi)
                bands.append(float(np.mean(np.log10(mag[m] + 1e-6))) if np.any(m) else -6.0)
            vec = np.array(bands, dtype=np.float32)
            vec = vec - np.mean(vec)
            if prev_spec is not None:
                diff = float(np.linalg.norm(vec - prev_spec))
                if diff > 2.3:
                    splice_jumps += 1
            prev_spec = vec

    # Continuity score: continuous 10s+ unbroken speech scores highest,
    # while brief natural sentence pauses (<=0.8s) without splice jumps only mildly penalize.
    unbroken_ratio = min(1.0, longest_run / max(10.0, dur * 0.85))
    continuity_score = unbroken_ratio - 0.14 * pause_count - 0.25 * splice_jumps
    if longest_run >= 10.0 and pause_count == 0 and splice_jumps == 0:
        continuity_score = max(continuity_score, 0.96)
    elif speech_ratio >= 0.72 and splice_jumps == 0 and longest_run >= 4.5:
        continuity_score = max(continuity_score, 0.45)
    continuity_score = float(np.clip(continuity_score, 0.0, 1.0))

    # 2) Dryness / No-BGM score (true dry studio voice drops below -52 dBFS in pauses)
    p5 = float(np.percentile(win_rms, 5))
    p10 = float(np.percentile(win_rms, 10))
    p85 = float(np.percentile(win_rms, 85))
    snr_p5 = p85 - p5

    # Spectral vocal concentration: speech core (180-3600 Hz) vs bass/high-freq BGM bed (<110 Hz or >4800 Hz)
    dryness_spec = 0.7
    if len(clip) >= 2048:
        mag = np.abs(np.fft.rfft(clip)) ** 2
        freqs = np.fft.rfftfreq(len(clip), 1.0 / sr)
        core_e = float(np.sum(mag[(freqs >= 180) & (freqs <= 3600)])) + 1e-12
        bass_e = float(np.sum(mag[(freqs >= 30) & (freqs < 110)]))
        hi_e = float(np.sum(mag[(freqs >= 4800) & (freqs <= 11000)]))
        bg_ratio = (bass_e + hi_e) / core_e
        dryness_spec = float(np.clip(1.0 - max(0.0, bg_ratio - 0.12) * 1.4, 0.0, 1.0))

    # Pure dry voice: snr_p5 >= 38 dB and p5 <= -52 dBFS.
    # Audible soft BGM (-35 to -44 dBFS, snr_p5 ~ 22-30 dB) scores 0.20-0.50 and triggers warning.
    snr_score = float(np.clip((snr_p5 - 18.0) / 22.0, 0.0, 1.0))
    abs_floor_score = float(np.clip((-p5 - 32.0) / 22.0, 0.0, 1.0))
    quiet_floor_score = 0.55 * snr_score + 0.45 * abs_floor_score
    dryness_score = float(np.clip(0.75 * quiet_floor_score + 0.25 * dryness_spec, 0.0, 1.0))
    if p5 > -47.0 and snr_p5 < 34.0:
        dryness_score = min(dryness_score, 0.52)

    # 3) Single-speaker purity via F0 pitch consistency
    f0s: list[float] = []
    frame_len = int(sr * 0.04)
    step = int(sr * 0.08)
    for pos in range(0, max(0, len(clip) - frame_len), step):
        seg = clip[pos : pos + frame_len]
        if float(np.sqrt(np.mean(seg**2))) < 0.02:
            continue
        f0 = _estimate_f0_hz(seg, sr)
        if f0 is not None:
            f0s.append(f0)

    single_speaker_score = 0.85
    median_f0 = 0.0
    warnings: list[str] = []
    if len(f0s) >= 8:
        arr = np.array(f0s, dtype=np.float32)
        low_male_ratio = float(np.mean(arr < 155.0))
        high_female_ratio = float(np.mean(arr > 205.0))
        q25, q75 = np.percentile(arr, [25, 75])
        med = float(np.median(arr))
        median_f0 = round(med, 1)
        iqr_rel = float((q75 - q25) / max(med, 1.0))
        # Bimodal male + female voices in same clip
        mixed_gender_penalty = 0.65 if (low_male_ratio > 0.18 and high_female_ratio > 0.25) else 0.0
        spread_penalty = max(0.0, iqr_rel - 0.35) * 1.1
        single_speaker_score = float(np.clip(1.0 - mixed_gender_penalty - spread_penalty, 0.0, 1.0))
        if mixed_gender_penalty > 0:
            warnings.append("检测到疑有男女/多人声线混入")

    if continuity_score < 0.6:
        warnings.append(f"存在拼接/停顿感（最长连续 {longest_run:.1f}s，停顿 {pause_count} 次）")
    if dryness_score < 0.58:
        warnings.append(f"检测到背景音乐或底噪（静音底噪 {p5:.1f} dBFS，信噪比 {snr_p5:.0f} dB）")

    # 4) Duration preference (gentle tie-breaker inside [min, max])
    dur_score = float(np.clip(1.0 - abs(dur - prefer_sec) / max(dur, prefer_sec, 1.0) * 0.4, 0.5, 1.0))

    overall = (
        0.34 * continuity_score
        + 0.38 * dryness_score
        + 0.20 * single_speaker_score
        + 0.08 * dur_score
    )
    # Extra penalty if speech ratio itself is too sparse
    if speech_ratio < 0.72:
        overall *= 0.8
    # Do not rank a BGM-heavy clip above a genuinely dry studio clip
    if dryness_score < 0.55:
        overall *= 0.82

    return ClipWindow(
        start=round(start, 2),
        end=round(end, 2),
        speech_ratio=round(speech_ratio, 3),
        speech_seconds=round(speech_sec, 2),
        longest_run_sec=round(longest_run, 2),
        pause_count=pause_count,
        splice_jumps=splice_jumps,
        continuity_score=round(continuity_score, 3),
        dryness_score=round(dryness_score, 3),
        single_speaker_score=round(single_speaker_score, 3),
        overall_score=round(float(overall), 3),
        median_f0_hz=median_f0,
        warnings=warnings,
    )


def select_top_windows(
    wav_path: Path,
    min_sec: float = 10.0,
    max_sec: float = 20.0,
    prefer_sec: float = 14.0,
    top_k: int = 1,
    min_separation_sec: float = 18.0,
    clip_start: float | None = None,
    clip_end: float | None = None,
) -> list[ClipWindow]:
    """Select up to top_k diverse, non-overlapping clean windows across the entire audio.

    Supports optional [clip_start, clip_end] bounds (e.g. skipping an intro where another character speaks).
    """
    samples, sr = load_pcm_wav(wav_path)
    duration = len(samples) / float(sr) if sr else 0.0
    hop_sec = 0.02
    rms_db = _frame_rms_db(samples, sr, hop_sec=hop_sec)
    runs = _adaptive_speech_runs(rms_db, hop_sec=hop_sec)

    bound_start = max(0.0, clip_start) if clip_start is not None else 0.0
    bound_end = min(duration, clip_end) if clip_end is not None else duration
    if bound_end <= bound_start + 1.0:
        bound_start, bound_end = 0.0, duration

    # If user explicitly specified a tight [clip_start, clip_end] range <= max_sec + 3s, honor it directly.
    if clip_start is not None and clip_end is not None and (bound_end - bound_start) <= max_sec + 3.0:
        return [
            evaluate_window_quality(
                samples, sr, rms_db, runs, bound_start, bound_end, hop_sec, prefer_sec
            )
        ]

    # Restrict speech runs to [bound_start, bound_end]
    bounded_runs: list[tuple[float, float]] = []
    for r0, r1 in runs:
        ov0, ov1 = max(bound_start, r0), min(bound_end, r1)
        if ov1 - ov0 >= 0.8:
            bounded_runs.append((ov0, ov1))

    if not bounded_runs:
        end = min(bound_end, bound_start + max_sec)
        return [evaluate_window_quality(samples, sr, rms_db, runs, bound_start, end, hop_sec, prefer_sec)]

    if (bound_end - bound_start) <= max_sec:
        s0 = max(bound_start, bounded_runs[0][0] - 0.12)
        e0 = min(bound_end, bounded_runs[-1][1] + 0.12)
        return [evaluate_window_quality(samples, sr, rms_db, runs, s0, e0, hop_sec, prefer_sec)]

    candidates: list[tuple[float, float]] = []

    # Candidate Type A: Unbroken single continuous runs >= min_sec
    for r0, r1 in bounded_runs:
        run_len = r1 - r0
        if run_len >= min_sec:
            if run_len <= max_sec:
                candidates.append((max(bound_start, r0 - 0.1), min(bound_end, r1 + 0.1)))
            else:
                for span in (prefer_sec, max_sec - 1.0, min_sec + 2.0):
                    span = min(max_sec, max(min_sec, span))
                    if span > run_len:
                        continue
                    t = r0
                    while t + span <= r1 + 0.05:
                        candidates.append((max(bound_start, t - 0.08), min(bound_end, t + span + 0.08)))
                        t += 2.5

    # Candidate Type B: Minimal-pause spans anchored on run boundaries
    for i, (r0, _) in enumerate(bounded_runs):
        win_start = max(bound_start, r0 - 0.1)
        for j in range(i, min(len(bounded_runs), i + 4)):
            win_end = min(bound_end, bounded_runs[j][1] + 0.1)
            span = win_end - win_start
            if span > max_sec:
                if (bounded_runs[j][0] - win_start) < max_sec and (win_end - win_start) > max_sec:
                    trimmed_end = min(bound_end, win_start + prefer_sec)
                    if (trimmed_end - win_start) >= min_sec:
                        candidates.append((win_start, trimmed_end))
                break
            if span >= min_sec:
                candidates.append((win_start, win_end))

    if not candidates:
        for r0, _ in bounded_runs:
            win_start = max(bound_start, r0 - 0.1)
            win_end = min(bound_end, win_start + prefer_sec)
            if win_end - win_start >= min_sec:
                candidates.append((win_start, win_end))

    dedup: list[tuple[float, float]] = []
    seen: set[tuple[int, int]] = set()
    for a, b in candidates:
        key = (int(round(a * 2)), int(round(b * 2)))
        if key not in seen:
            seen.add(key)
            dedup.append((a, b))

    # Sample evenly across the entire timeline so late segments are never truncated!
    if len(dedup) > 360:
        indices = np.linspace(0, len(dedup) - 1, 360, dtype=int)
        dedup = [dedup[int(idx)] for idx in indices]

    evaluated = [
        evaluate_window_quality(samples, sr, rms_db, runs, a, b, hop_sec, prefer_sec)
        for a, b in dedup
    ]
    evaluated.sort(key=lambda w: w.overall_score, reverse=True)

    if not evaluated:
        end = min(bound_end, bound_start + max_sec)
        return [evaluate_window_quality(samples, sr, rms_db, runs, bound_start, end, hop_sec, prefer_sec)]

    chosen: list[ClipWindow] = []
    for w in evaluated:
        # Enforce non-overlapping + time spread so candidates cover different parts of long videos
        if all((w.end + min_separation_sec <= c.start) or (w.start >= c.end + min_separation_sec) for c in chosen):
            chosen.append(w)
            if len(chosen) >= top_k:
                break

    if len(chosen) < top_k:
        for w in evaluated:
            if all((w.end <= c.start) or (w.start >= c.end) for c in chosen):
                chosen.append(w)
                if len(chosen) >= top_k:
                    break

    return chosen


def select_best_window(
    wav_path: Path,
    min_sec: float = 10.0,
    max_sec: float = 20.0,
    prefer_sec: float = 14.0,
) -> ClipWindow:
    """Pick the single cleanest, most continuous speech window within [min_sec, max_sec]."""
    return select_top_windows(wav_path, min_sec=min_sec, max_sec=max_sec, prefer_sec=prefer_sec, top_k=1)[0]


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
