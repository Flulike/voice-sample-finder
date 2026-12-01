from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from .audio import (
    download_audio_and_subs,
    export_clean_clip,
    get_wav_duration,
    normalize_to_pcm_wav,
    select_top_windows,
)
from .models import PreparedClip, PreparedSample, SearchResult
from .searcher import search_all
from .transcriber import extract_subtitle_hint, transcribe_clip

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "output"


def slugify(text: str) -> str:
    s = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff-]+", "_", text.strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:60] or "voice_sample"


def _get_or_download_cached_wav(
    url: str,
    output_root: Path,
    sample_rate: int = 24000,
    cookies_from_browser: str | None = None,
    proxy: str | None = None,
) -> tuple[Path, str, str, float, list[Path]]:
    """Cache normalized full PCM WAV by URL so manual re-slicing needs no re-download."""
    cache_dir = output_root / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{url}|{sample_rate}".encode("utf-8")).hexdigest()[:16]
    cached_wav = cache_dir / f"{key}.wav"
    cached_meta = cache_dir / f"{key}.json"

    if cached_wav.is_file() and cached_meta.is_file():
        meta = json.loads(cached_meta.read_text(encoding="utf-8"))
        return (
            cached_wav,
            meta.get("title", "cached_audio"),
            meta.get("platform", "video"),
            get_wav_duration(cached_wav),
            [],
        )

    with tempfile.TemporaryDirectory(prefix="vf_") as tmp:
        tmp_dir = Path(tmp)
        raw_audio, title, platform, sub_paths = download_audio_and_subs(
            url, tmp_dir, cookies_from_browser=cookies_from_browser, proxy=proxy
        )
        raw_dur = normalize_to_pcm_wav(raw_audio, cached_wav, sample_rate=sample_rate)
        cached_meta.write_text(
            json.dumps({"url": url, "title": title, "platform": platform, "raw_duration": raw_dur}, ensure_ascii=False),
            encoding="utf-8",
        )
        return cached_wav, title, platform, raw_dur, sub_paths


def _resolve_output_dir(output_root: Path, name: str, url: str) -> tuple[str, Path]:
    """Keep different source URLs in separate folders even if the user leaves the same save name."""
    base_slug = slugify(name)
    candidate = output_root / base_slug
    meta_file = candidate / f"{base_slug}_meta.json"
    if meta_file.is_file():
        try:
            existing_url = json.loads(meta_file.read_text(encoding="utf-8")).get("source_url", "")
            if existing_url and existing_url != url:
                url_tag = hashlib.sha1(url.encode("utf-8")).hexdigest()[:6]
                slug = f"{base_slug}_{url_tag}"
                return slug, output_root / slug
        except Exception:
            pass
    return base_slug, candidate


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
    start_sec: float | None = None,
    end_sec: float | None = None,
    top_k: int | None = None,
    proxy: str | None = None,
) -> PreparedSample:
    """Download/cache URL, extract 1..K clean continuous 10-20s clips (or exact [start, end]), and transcribe."""
    slug, out_dir = _resolve_output_dir(output_root, name, url)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_wav, title, platform, raw_dur, sub_paths = _get_or_download_cached_wav(
        url,
        output_root=output_root,
        sample_rate=sample_rate,
        cookies_from_browser=cookies_from_browser,
        proxy=proxy,
    )

    is_manual_exact = (
        start_sec is not None
        and end_sec is not None
        and (end_sec - start_sec) <= max_sec + 3.0
    )
    if top_k is None:
        effective_k = 1 if is_manual_exact else (3 if raw_dur >= 60.0 else 1)
    else:
        effective_k = max(1, top_k)

    windows = select_top_windows(
        full_wav,
        min_sec=min_sec,
        max_sec=max_sec,
        prefer_sec=prefer_sec,
        top_k=effective_k,
        clip_start=start_sec,
        clip_end=end_sec,
    )

    notes: list[str] = []
    if raw_dur < min_sec:
        notes.append(
            f"Source audio is {raw_dur:.1f}s (shorter than {min_sec:.0f}s); kept full trimmed speech."
        )
    if windows and windows[0].warnings:
        notes.extend(windows[0].warnings)

    range_tag = f"{int(round(min_sec))}_{int(round(max_sec))}s"
    clips: list[PreparedClip] = []

    for idx, win in enumerate(windows, start=1):
        if is_manual_exact:
            stem = f"{slug}_custom_{int(round(win.start))}_{int(round(win.end))}s"
            label = f"custom_{int(round(win.start))}_{int(round(win.end))}s"
        elif len(windows) == 1:
            stem = f"{slug}_{range_tag}"
            label = f"clip_{range_tag}"
        else:
            stem = f"{slug}_{range_tag}_p{idx}"
            label = f"clip_{range_tag}_#{idx}"

        out_wav = out_dir / f"{stem}.wav"
        out_txt = out_dir / f"{stem}.txt"
        out_srt = out_dir / f"{stem}.srt"
        actual_dur = export_clean_clip(
            full_wav, out_wav, win.start, win.end, sample_rate=sample_rate
        )
        plain_text, srt_text, detected_lang = transcribe_clip(
            out_wav, language=language, model_size=whisper_model
        )
        sub_hint = extract_subtitle_hint(sub_paths, win.start, win.end)

        out_txt.write_text(plain_text + "\n", encoding="utf-8")
        out_srt.write_text(srt_text, encoding="utf-8")
        clips.append(
            PreparedClip(
                label=label,
                wav_path=str(out_wav),
                txt_path=str(out_txt),
                srt_path=str(out_srt),
                duration=round(actual_dur, 2),
                start_sec=win.start,
                end_sec=win.end,
                speech_ratio=win.speech_ratio,
                language=detected_lang,
                transcript=plain_text,
                subtitle_hint=sub_hint,
                longest_run_sec=win.longest_run_sec,
                pause_count=win.pause_count,
                continuity_score=win.continuity_score,
                dryness_score=win.dryness_score,
                single_speaker_score=win.single_speaker_score,
                overall_score=win.overall_score,
                median_f0_hz=win.median_f0_hz,
                warnings=win.warnings,
            )
        )

    # Preserve previous clips if this was a manual custom re-slice on an existing folder
    meta_path = out_dir / f"{slug}_meta.json"
    if is_manual_exact and meta_path.is_file():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            old_clips = [c for c in old_meta.get("clips", []) if c.get("wav_path") != clips[0].wav_path]
            for oc in old_clips:
                clips.append(PreparedClip(**oc))
        except Exception:
            pass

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
                    top_k=1,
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

            if c0.continuity_score >= 0.85 and c0.dryness_score >= 0.65 and c0.single_speaker_score >= 0.80:
                break
            if evaluated >= max_eval:
                break

        if best_sample is None:
            return candidates, None

        slug = slugify(label)
        final_dir = output_root / slug
        if final_dir.exists():
            shutil.rmtree(final_dir)
        final_dir.mkdir(parents=True, exist_ok=True)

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
