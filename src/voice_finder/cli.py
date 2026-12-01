from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from .audio import parse_timestamp
from .pipeline import DEFAULT_OUTPUT_ROOT, auto_find_and_prepare, prepare_from_url
from .searcher import extract_direct_audio_links, search_all, search_all_with_warnings

app = typer.Typer(
    name="voice-finder",
    help="Find, download, slice (10-20s continuous solo speech), and transcribe voice samples for VoiceStudio.",
    no_args_is_help=True,
)
console = Console()


def _fmt_dur(sec: float | None) -> str:
    if sec is None:
        return "?"
    m, s = divmod(int(round(sec)), 60)
    return f"{m}:{s:02d} ({sec:.0f}s)"


@app.command()
def search(
    query: str = typer.Argument(..., help="Character name (or query), e.g. '灰原哀' or '涼風青葉'"),
    cv: str = typer.Option("", "--cv", help="Optional CV / voice actor name, e.g. '林原めぐみ'"),
    mode: str = typer.Option("character", "--mode", help="Search mode: 'character' (default) or 'cv'"),
    platforms: str = typer.Option("bilibili,youtube", help="Comma-separated: bilibili,youtube"),
    limit: int = typer.Option(8, help="Max results per platform per query"),
    proxy: Optional[str] = typer.Option(None, "--proxy", help="Proxy URL for YouTube (e.g. http://127.0.0.1:7890)"),
    raw_query: bool = typer.Option(False, help="Do not expand query with voice keywords"),
) -> None:
    """Search Bilibili & YouTube for relevant solo voice-sample candidates."""
    plats = tuple(p.strip().lower() for p in platforms.split(",") if p.strip())
    results, warnings = search_all_with_warnings(
        query, cv=cv, platforms=plats, limit_per_platform=limit, expand_keywords=not raw_query, mode=mode, proxy=proxy
    )
    for w in warnings:
        console.print(f"[yellow]⚠ {w}[/yellow]")

    table = Table(title=f"Voice Sample Candidates: {query}")
    table.add_column("#", style="dim", width=3)
    table.add_column("Platform", style="cyan", width=9)
    table.add_column("Score", justify="right", width=6)
    table.add_column("Duration", width=13)
    table.add_column("Title", overflow="fold")
    table.add_column("URL", style="blue", overflow="fold")

    for i, r in enumerate(results[:20], start=1):
        table.add_row(str(i), r.platform, f"{r.score:.0f}", _fmt_dur(r.duration), r.title, r.url)

    console.print(table)


@app.command("extract-page")
def extract_page(
    url: str = typer.Argument(..., help="Agency profile or web page URL containing mp3/wav samples"),
) -> None:
    """Extract direct audio links (.mp3/.wav) from a CV agency profile page."""
    links = extract_direct_audio_links(url)
    if not links:
        console.print("[yellow]No direct audio files found on that page.[/yellow]")
        raise typer.Exit(1)
    for i, r in enumerate(links, start=1):
        console.print(f"{i}. [cyan]{r.title}[/cyan]\n   {r.url}")


@app.command()
def fetch(
    url: str = typer.Argument(..., help="YouTube, Bilibili, or direct audio URL"),
    name: str = typer.Option(..., "--name", "-n", help="Output character/voice name"),
    out: Path = typer.Option(DEFAULT_OUTPUT_ROOT, "--out", "-o", help="Output directory"),
    min_sec: float = typer.Option(10.0, help="Minimum target clip duration in seconds"),
    max_sec: float = typer.Option(20.0, help="Maximum target clip duration in seconds"),
    prefer_sec: float = typer.Option(14.0, help="Preferred clip duration in seconds"),
    start: Optional[str] = typer.Option(None, "--start", "-s", help="Start timestamp (e.g. '2:35' or '155')"),
    end: Optional[str] = typer.Option(None, "--end", "-e", help="End timestamp (e.g. '2:50' or '170')"),
    candidates: Optional[int] = typer.Option(None, "--candidates", "-k", help="Number of diverse clips (default: 3 for >=60s videos)"),
    lang: Optional[str] = typer.Option("ja", help="Whisper language code (ja, zh, en, or 'auto')"),
    model: str = typer.Option("small", help="Whisper model size: tiny, base, small, medium"),
    extra_sweetspot: bool = typer.Option(False, help="Also export an extra 10-15s short clip when max_sec > 22"),
    cookies: Optional[str] = typer.Option(None, help="Browser for cookies if needed (e.g. chrome, safari)"),
) -> None:
    """Download a URL, cut cleanest continuous 10-20s clips (or exact --start/--end), and transcribe."""
    whisper_lang = None if (lang is None or lang.lower() == "auto") else lang
    sample = prepare_from_url(
        url=url,
        name=name,
        output_root=out,
        min_sec=min_sec,
        max_sec=max_sec,
        prefer_sec=prefer_sec,
        make_sweetspot=extra_sweetspot,
        language=whisper_lang,
        whisper_model=model,
        cookies_from_browser=cookies,
        start_sec=parse_timestamp(start),
        end_sec=parse_timestamp(end),
        top_k=candidates,
    )
    console.print(f"[green]Done![/green] Source: {sample.source_title} ({sample.platform}, raw {sample.raw_duration:.1f}s)")
    for clip in sample.clips:
        f0_txt = f" | 基频 ~{clip.median_f0_hz:.0f}Hz" if clip.median_f0_hz else ""
        console.print(
            f"\n[bold cyan]{clip.label}[/bold cyan] ({clip.duration:.1f}s [{clip.start_sec:.1f}s–{clip.end_sec:.1f}s]{f0_txt} | "
            f"综合分 {clip.overall_score*100:.0f} | 连续 {clip.continuity_score*100:.0f}% "
            f"(最长连续段 {clip.longest_run_sec:.1f}s, 停顿 {clip.pause_count}次) | "
            f"无BGM纯净 {clip.dryness_score*100:.0f}% | 单人声线 {clip.single_speaker_score*100:.0f}%)\n"
            f"  WAV: {clip.wav_path}\n"
            f"  TXT: {clip.txt_path}\n"
            f"  台本: {clip.transcript}"
        )
        for w in clip.warnings:
            console.print(f"  [yellow]⚠ {w}[/yellow]")


@app.command()
def auto(
    query: str = typer.Argument(..., help="Character name to search and auto-prepare"),
    cv: str = typer.Option("", "--cv", help="Optional CV / voice actor name"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Output folder name"),
    platforms: str = typer.Option("bilibili,youtube", help="Comma-separated: bilibili,youtube"),
    out: Path = typer.Option(DEFAULT_OUTPUT_ROOT, "--out", "-o", help="Output directory"),
    min_sec: float = typer.Option(10.0, help="Minimum target clip duration"),
    max_sec: float = typer.Option(20.0, help="Maximum target clip duration"),
    prefer_sec: float = typer.Option(14.0, help="Preferred clip duration"),
    lang: Optional[str] = typer.Option("ja", help="Whisper language code"),
    model: str = typer.Option("small", help="Whisper model size"),
) -> None:
    """Search, evaluate candidates for continuity/dryness/single-speaker, slice 10-20s, and transcribe."""
    plats = tuple(p.strip().lower() for p in platforms.split(",") if p.strip())
    whisper_lang = None if (lang is None or lang.lower() == "auto") else lang
    candidates, sample = auto_find_and_prepare(
        query=query,
        cv=cv,
        name=name,
        platforms=plats,
        output_root=out,
        min_sec=min_sec,
        max_sec=max_sec,
        prefer_sec=prefer_sec,
        language=whisper_lang,
        whisper_model=model,
    )
    console.print(f"Found {len(candidates)} candidate(s).")
    if not sample:
        console.print("[red]Could not download/prepare any valid speech candidate automatically.[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Prepared:[/green] {sample.source_title} -> {sample.output_dir}")
    for clip in sample.clips:
        console.print(
            f"  - {clip.label}: {clip.duration:.1f}s | 综合 {clip.overall_score*100:.0f} "
            f"(连续 {clip.continuity_score*100:.0f}%, 最长段 {clip.longest_run_sec:.1f}s, "
            f"无BGM {clip.dryness_score*100:.0f}%, 单人 {clip.single_speaker_score*100:.0f}%)\n"
            f"    WAV: {clip.wav_path}\n"
            f"    台本: {clip.transcript}"
        )
        for w in clip.warnings:
            console.print(f"    [yellow]⚠ {w}[/yellow]")


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8765, help="Port for local web UI"),
) -> None:
    """Launch the local Voice Sample Finder web UI."""
    console.print(f"[bold green]Voice Sample Finder UI[/bold green] -> http://{host}:{port}")
    uvicorn.run("voice_finder.web:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
