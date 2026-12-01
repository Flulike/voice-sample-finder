from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path

from .audio import (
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
    min_sec: float = 10.0,
    max_sec: float = 20.0,
    prefer_sec: float = 14.0,
    make_sweetspot: bool = False,
    language: str | None = "ja",
    whisper_model: str = "small",
    sample_rate: int = 24000,
    cookies_from_browser: str | None = None,
) -> PreparedSample:
    """Download URL, extract cleanest continuous 10-20s solo speech clip, and transcribe."""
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

        main_win = select_best_window(
            full_wav,
            min_sec=min_sec,
            max_sec=max_sec,
            prefer_sec=prefer_sec,
        )

        notes: list[str] = list(main_win.warnings)
        if raw_dur < min_sec:
            notes.append(
                f"Source audio is {raw_dur:.1f}s (shorter than {min_sec:.0f}s); kept full trimmed speech."
            )

        clips: list[PreparedClip] = []

        # 1) Primary target VoiceStudio clip (default 10-20s continuous dry solo voice)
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
                longest_run_sec=main_win.longest_run_sec,
                pause_count=main_win.pause_count,
                continuity_score=main_win.continuity_score,
                dryness_score=main_win.dryness_score,
                single_speaker_score=main_win.single_speaker_score,
                overall_score=main_win.overall_score,
                warnings=main_win.warnings,
            )
        )

        # 2) Optional extra 10-15s continuous clip when user explicitly asks for a longer primary range
        if make_sweetspot and actual_dur > 22.0:
            sweet_win = select_best_window(
                full_wav,
                min_sec=10.0,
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
                    longest_run_sec=sweet_win.longest_run_sec,
                    pause_count=sweet_win.pause_count,
                    continuity_score=sweet_win.continuity_score,
                    dryness_score=sweet_win.dryness_score,
                    single_speaker_score=sweet_win.single_speaker_score,
                    overall_score=sweet_win.overall_score,
                    warnings=sweet_win.warnings,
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
    cv: str = "",
    name: str | None = None,
    platforms: tuple[str, ...] = ("bilibili", "youtube"),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    min_sec: float = 10.0,
    max_sec: float = 20.0,
    prefer_sec: float = 14.0,
    language: str | None = "ja",
    whisper_model: str = "small",
    max_eval: int = 4,
    mode: str = "character",
) -> tuple[list[SearchResult], PreparedSample | None]:
    """Search candidates, evaluate up to max_eval valid speech sources, and keep the cleanest continuous one."""
    candidates = search_all(query, cv=cv, platforms=platforms, limit_per_platform=8, mode=mode)
    label = name or query

    ordered = sorted(
        candidates,
        key=lambda c: (
            1 if (c.duration is None or c.duration >= min_sec) else 0,
            c.score,
        ),
        reverse=True,
    )

    best_sample: PreparedSample | None = None
    best_score = -1.0
    evaluated = 0

    with tempfile.TemporaryDirectory(prefix="vf_eval_") as eval_tmp:
        eval_root = Path(eval_tmp)
        for idx, cand in enumerate(ordered[:10]):
            try:
                sample = prepare_from_url(
                    url=cand.url,
                    name=f"cand_{idx}",
                    output_root=eval_root,
                    min_sec=min_sec,
                    max_sec=max_sec,
                    prefer_sec=prefer_sec,
                    language=language,
                    whisper_model=whisper_model,
                )
            except Exception:
                continue

            if not sample.clips:
                continue
            c0 = sample.clips[0]
            if len(c0.transcript.strip()) < 8:
                continue

            evaluated += 1
            if c0.overall_score > best_score:
                best_score = c0.overall_score
                best_sample = sample

            # Early stop if we found a very clean, continuous single-speaker clip
            if c0.continuity_score >= 0.85 and c0.dryness_score >= 0.65 and c0.single_speaker_score >= 0.80:
                break
            if evaluated >= max_eval:
                break

        if best_sample is None:
            return candidates, None

        # Move winning candidate into final output_root/slug
        slug = slugify(label)
        final_dir = output_root / slug
        if final_dir.exists():
            shutil.rmtree(final_dir)
        final_dir.mkdir(parents=True, exist_ok=True)

        src_dir = Path(best_sample.output_dir)
        old_slug = slugify(best_sample.name)
        for clip in best_sample.clips:
            for attr in ("wav_path", "txt_path", "srt_path"):
                src_p = Path(getattr(clip, attr))
                new_name = src_p.name.replace(old_slug, slug, 1)
                dst_p = final_dir / new_name
                shutil.copy2(src_p, dst_p)
                setattr(clip, attr, str(dst_p))

        best_sample.name = label
        best_sample.output_dir = str(final_dir)
        (final_dir / f"{slug}_meta.json").write_text(
            json.dumps(best_sample.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return candidates, best_sample
