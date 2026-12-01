from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from .audio import (
    detect_silences,
    download_audio_and_subs,
    export_clean_clip,
    normalize_to_pcm_wav,
    select_best_window,
)
from .models import PreparedClip, PreparedSample, SearchResult
from .searcher import search_all
from .transcriber import extract_subtitle_hint, transcribe_clip

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "output"


def slugify(text: str) -> str:
    s = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff-]+", "_", text.strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:60] or "voice_sample"


def prepare_from_url(
    url: str,
    name: str,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    min_sec: float = 12.0,
    max_sec: float = 24.0,
    prefer_sec: float = 18.0,
    make_sweetspot: bool = False,
    language: str | None = "ja",
    whisper_model: str = "small",
    sample_rate: int = 24000,
    cookies_from_browser: str | None = None,
) -> PreparedSample:
    """Download URL, extract clean 12-24s speech clip, and transcribe."""
    slug = slugify(name)
    out_dir = output_root / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    range_tag = f"{int(round(min_sec))}_{int(round(max_sec))}s"

    with tempfile.TemporaryDirectory(prefix="vf_") as tmp:
        tmp_dir = Path(tmp)
        raw_audio, title, platform, sub_paths = download_audio_and_subs(
            url, tmp_dir, cookies_from_browser=cookies_from_browser
        )
        full_wav = tmp_dir / "full_pcm.wav"
        raw_dur = normalize_to_pcm_wav(raw_audio, full_wav, sample_rate=sample_rate)
        silences = detect_silences(full_wav)

        main_win = select_best_window(
            raw_dur,
            silences,
            min_sec=min_sec,
            max_sec=max_sec,
            prefer_sec=prefer_sec,
        )

        notes: list[str] = []
        if raw_dur < min_sec:
            notes.append(
                f"Source audio is {raw_dur:.1f}s (shorter than {min_sec:.0f}s); kept full trimmed speech."
            )

        clips: list[PreparedClip] = []

        # 1) Primary target VoiceStudio clip (default 12-24s)
        main_wav = out_dir / f"{slug}_{range_tag}.wav"
        main_txt = out_dir / f"{slug}_{range_tag}.txt"
        main_srt = out_dir / f"{slug}_{range_tag}.srt"
        actual_dur = export_clean_clip(
            full_wav, main_wav, main_win.start, main_win.end, sample_rate=sample_rate
        )
        plain_text, srt_text, detected_lang = transcribe_clip(
            main_wav, language=language, model_size=whisper_model
        )
        sub_hint = extract_subtitle_hint(sub_paths, main_win.start, main_win.end)

        main_txt.write_text(plain_text + "\n", encoding="utf-8")
        main_srt.write_text(srt_text, encoding="utf-8")
        clips.append(
            PreparedClip(
                label=f"clip_{range_tag}",
                wav_path=str(main_wav),
                txt_path=str(main_txt),
                srt_path=str(main_srt),
                duration=round(actual_dur, 2),
                start_sec=main_win.start,
                end_sec=main_win.end,
                speech_ratio=main_win.speech_ratio,
                language=detected_lang,
                transcript=plain_text,
                subtitle_hint=sub_hint,
            )
        )

        # 2) Optional extra 8-15s short clip when user explicitly requests a longer primary range
        if make_sweetspot and actual_dur > 24.0:
            sweet_win = select_best_window(
                raw_dur,
                silences,
                min_sec=8.0,
                max_sec=15.0,
                prefer_sec=12.0,
            )
            sweet_wav = out_dir / f"{slug}_12s_sweetspot.wav"
            sweet_txt = out_dir / f"{slug}_12s_sweetspot.txt"
            sweet_srt = out_dir / f"{slug}_12s_sweetspot.srt"
            sweet_dur = export_clean_clip(
                full_wav, sweet_wav, sweet_win.start, sweet_win.end, sample_rate=sample_rate
            )
            sw_plain, sw_srt, sw_lang = transcribe_clip(
                sweet_wav, language=language, model_size=whisper_model
            )
            sw_hint = extract_subtitle_hint(sub_paths, sweet_win.start, sweet_win.end)
            sweet_txt.write_text(sw_plain + "\n", encoding="utf-8")
            sweet_srt.write_text(sw_srt, encoding="utf-8")
            clips.append(
                PreparedClip(
                    label="sweetspot_12s",
                    wav_path=str(sweet_wav),
                    txt_path=str(sweet_txt),
                    srt_path=str(sweet_srt),
                    duration=round(sweet_dur, 2),
                    start_sec=sweet_win.start,
                    end_sec=sweet_win.end,
                    speech_ratio=sweet_win.speech_ratio,
                    language=sw_lang,
                    transcript=sw_plain,
                    subtitle_hint=sw_hint,
                )
            )

    sample = PreparedSample(
        name=name,
        source_url=url,
        source_title=title,
        platform=platform,
        raw_duration=round(raw_dur, 2),
        output_dir=str(out_dir),
        clips=clips,
        notes=notes,
    )
    meta_path = out_dir / f"{slug}_meta.json"
    meta_path.write_text(json.dumps(sample.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return sample


def auto_find_and_prepare(
    query: str,
    name: str | None = None,
    platforms: tuple[str, ...] = ("bilibili", "youtube"),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    min_sec: float = 12.0,
    max_sec: float = 24.0,
    prefer_sec: float = 18.0,
    language: str | None = "ja",
    whisper_model: str = "small",
) -> tuple[list[SearchResult], PreparedSample | None]:
    """Search for candidates and prepare the top valid speech match."""
    candidates = search_all(query, platforms=platforms, limit_per_platform=8)
    label = name or query

    # Prefer candidates >= min_sec (or unknown duration) with positive speech score
    ordered = sorted(
        candidates,
        key=lambda c: (
            1 if (c.duration is None or c.duration >= min_sec) else 0,
            c.score,
        ),
        reverse=True,
    )

    for cand in ordered[:6]:
        try:
            prepared = prepare_from_url(
                url=cand.url,
                name=label,
                output_root=output_root,
                min_sec=min_sec,
                max_sec=max_sec,
                prefer_sec=prefer_sec,
                language=language,
                whisper_model=whisper_model,
            )
            if prepared.clips and len(prepared.clips[0].transcript.strip()) >= 6:
                return candidates, prepared
        except Exception:
            continue

    return candidates, None
