from __future__ import annotations

import html as html_lib
import json
import re
from urllib.parse import quote, urljoin

import httpx
from bs4 import BeautifulSoup
from yt_dlp import YoutubeDL

from .models import SearchResult

# Keywords that usually indicate clean, dry, solo continuous voice material.
POSITIVE_KEYWORDS = (
    "無bgm",
    "无bgm",
    "bgmなし",
    "干声",
    "纯人声",
    "純粋",
    "ボイスサンプル",
    "サンプルボイス",
    "voice sample",
    "モノローグ",
    "朗読",
    "ひとりしゃべり",
    "フリートーク",
    "ラジオ",
    "广播",
    "生放送",
    "voice lines",
    "voicelines",
    "セリフ",
    "台词",
    "台本",
    "语音",
    "声优",
    "monologue",
    "トーク",
    "interview",
)

NEGATIVE_KEYWORDS = (
    "歌ってみた",
    "キャラソン",
    "character song",
    "karaoke",
    "カラオケ",
    "nightcore",
    "remix",
    "amv",
    "mad",
    "full ver",
    "op ",
    "ed ",
    "opening",
    "ending",
    "live concert",
    "歌枠",
    "ost",
    "reaction",
    "名言集",
    "語録",
    "语录",
    "掛け合い",
    "対談",
    "コラボ",
)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ja,zh-CN;q=0.9,zh;q=0.8,en;q=0.7",
}


def score_candidate(title: str, duration: float | None, channel: str = "") -> tuple[float, str]:
    """Score a search candidate for VoiceStudio reference-audio suitability."""
    text = f"{title} {channel}".lower()
    score = 0.0
    reasons: list[str] = []

    pos_hits = [kw for kw in POSITIVE_KEYWORDS if kw.lower() in text]
    neg_hits = [kw for kw in NEGATIVE_KEYWORDS if kw.lower() in text]

    if pos_hits:
        score += min(45.0, 15.0 * len(pos_hits))
        reasons.append(f"+speech({','.join(pos_hits[:3])})")
    if neg_hits:
        score -= min(50.0, 20.0 * len(neg_hits))
        reasons.append(f"-music/noise({','.join(neg_hits[:2])})")

    if duration is not None:
        if 10 <= duration <= 20:
            score += 30.0
            reasons.append("exact 10-20s")
        elif 20 < duration <= 180:
            score += 24.0
            reasons.append("good 20s-3m source")
        elif 180 < duration <= 900:
            score += 14.0
            reasons.append("long source (needs slicing)")
        elif 6 <= duration < 10:
            score += 4.0
            reasons.append("short 6-10s")
        elif duration < 6:
            score -= 15.0
            reasons.append("too short <6s")
        elif duration > 2400:
            score -= 10.0
            reasons.append("very long >40m")

    return round(score, 1), "; ".join(reasons) if reasons else "general match"


def _parse_duration_str(raw: str | int | float | None) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if not s:
        return None
    if s.isdigit():
        return float(s)
    parts = s.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    return None


def search_youtube(query: str, limit: int = 8) -> list[SearchResult]:
    """Search YouTube via yt-dlp flat extraction."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
    }
    results: list[SearchResult] = []
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)
    for entry in (info or {}).get("entries") or []:
        if not entry:
            continue
        vid = entry.get("id")
        url = entry.get("url") or (f"https://www.youtube.com/watch?v={vid}" if vid else "")
        if url and not url.startswith("http"):
            url = f"https://www.youtube.com/watch?v={url}"
        title = entry.get("title") or "Untitled"
        duration = _parse_duration_str(entry.get("duration"))
        channel = entry.get("channel") or entry.get("uploader") or ""
        score, reason = score_candidate(title, duration, channel)
        results.append(
            SearchResult(
                platform="youtube",
                title=title,
                url=url,
                duration=duration,
                channel=channel,
                view_count=entry.get("view_count"),
                score=score,
                reason=reason,
                thumbnail=entry.get("thumbnail") or "",
            )
        )
    return results


def _clean_html_tags(text: str) -> str:
    return html_lib.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def search_bilibili(query: str, limit: int = 8) -> list[SearchResult]:
    """Search Bilibili videos via web API (with buvid3 warmup) and HTML fallback."""
    results: list[SearchResult] = []
    with httpx.Client(headers=DEFAULT_HEADERS, timeout=15.0, follow_redirects=True) as client:
        # Warm up cookies so Bilibili search API doesn't reject with 412.
        try:
            client.get("https://www.bilibili.com")
        except httpx.HTTPError:
            pass

        api_url = (
            "https://api.bilibili.com/x/web-interface/search/type"
            f"?search_type=video&keyword={quote(query)}&page=1&page_size={limit}"
        )
        try:
            resp = client.get(api_url, headers={"Referer": "https://search.bilibili.com/"})
            if resp.status_code == 200:
                payload = resp.json()
                items = ((payload.get("data") or {}).get("result")) or []
                for item in items[:limit]:
                    bvid = item.get("bvid")
                    if not bvid:
                        continue
                    title = _clean_html_tags(item.get("title", ""))
                    duration = _parse_duration_str(item.get("duration"))
                    author = item.get("author") or ""
                    score, reason = score_candidate(title, duration, author)
                    pic = item.get("pic") or ""
                    if pic.startswith("//"):
                        pic = f"https:{pic}"
                    results.append(
                        SearchResult(
                            platform="bilibili",
                            title=title,
                            url=f"https://www.bilibili.com/video/{bvid}",
                            duration=duration,
                            channel=author,
                            view_count=item.get("play"),
                            score=score,
                            reason=reason,
                            thumbnail=pic,
                        )
                    )
                if results:
                    return results
        except Exception:
            pass

        # Fallback: scrape search.bilibili.com page links for BV IDs
        try:
            html_resp = client.get(f"https://search.bilibili.com/all?keyword={quote(query)}")
            if html_resp.status_code == 200:
                soup = BeautifulSoup(html_resp.text, "html.parser")
                seen: set[str] = set()
                for a in soup.find_all("a", href=True):
                    m = re.search(r"bilibili\.com/video/(BV[0-9A-Za-z]+)", a["href"])
                    if not m:
                        continue
                    bvid = m.group(1)
                    if bvid in seen:
                        continue
                    seen.add(bvid)
                    title = a.get("title") or a.get_text(" ", strip=True) or bvid
                    score, reason = score_candidate(title, None)
                    results.append(
                        SearchResult(
                            platform="bilibili",
                            title=title,
                            url=f"https://www.bilibili.com/video/{bvid}",
                            score=score,
                            reason=reason,
                        )
                    )
                    if len(results) >= limit:
                        break
        except Exception:
            pass
    return results


def extract_direct_audio_links(page_url: str) -> list[SearchResult]:
    """Extract embedded mp3/wav/m4a audio files from talent agency or info pages."""
    results: list[SearchResult] = []
    with httpx.Client(headers=DEFAULT_HEADERS, timeout=15.0, follow_redirects=True) as client:
        resp = client.get(page_url)
        resp.raise_for_status()
        html = resp.text

    soup = BeautifulSoup(html, "html.parser")
    page_title = (soup.title.get_text(strip=True) if soup.title else "") or page_url
    found_urls: list[str] = []

    for tag in soup.find_all(["audio", "source", "a"]):
        for attr in ("src", "href", "data-src", "data-voice"):
            val = tag.get(attr)
            if val and re.search(r"\.(mp3|wav|m4a|ogg|flac)(\?|$)", val, re.I):
                found_urls.append(urljoin(page_url, val))

    # Also catch JS/inline string audio paths (e.g., ./files/voice/tr-SAORI...mp3)
    for m in re.finditer(r"""['"]([^'"\s]+\.(?:mp3|wav|m4a|ogg))['"]""", html, re.I):
        found_urls.append(urljoin(page_url, m.group(1)))

    seen: set[str] = set()
    for idx, audio_url in enumerate(found_urls, start=1):
        if audio_url in seen:
            continue
        seen.add(audio_url)
        filename = audio_url.rsplit("/", 1)[-1].split("?")[0]
        results.append(
            SearchResult(
                platform="direct",
                title=f"{page_title} - {filename or f'sample_{idx}'}",
                url=audio_url,
                score=40.0,
                reason="direct agency/page audio file",
            )
        )
    return results


def build_search_queries(subject: str) -> list[str]:
    """Expand a user query into targeted dry solo voice-sample queries."""
    base = subject.strip()
    return [
        f"{base} ボイスサンプル 無BGM",
        f"{base} 干声 无BGM 语音",
        f"{base} ラジオ トーク",
        base,
    ]


def search_all(
    query: str,
    platforms: tuple[str, ...] = ("bilibili", "youtube"),
    limit_per_platform: int = 8,
    expand_keywords: bool = True,
) -> list[SearchResult]:
    """Search across enabled platforms and return deduplicated, scored results."""
    queries = build_search_queries(query)[:2] if expand_keywords else [query]
    seen_urls: set[str] = set()
    all_results: list[SearchResult] = []

    for q in queries:
        if "bilibili" in platforms:
            try:
                for r in search_bilibili(q, limit=limit_per_platform):
                    if r.url not in seen_urls:
                        seen_urls.add(r.url)
                        all_results.append(r)
            except Exception:
                pass
        if "youtube" in platforms:
            try:
                for r in search_youtube(q, limit=limit_per_platform):
                    if r.url not in seen_urls:
                        seen_urls.add(r.url)
                        all_results.append(r)
            except Exception:
                pass

    all_results.sort(key=lambda r: (r.score, r.view_count or 0), reverse=True)
    return all_results
