from __future__ import annotations

import html as html_lib
import re
from urllib.parse import quote, urljoin

import httpx
from bs4 import BeautifulSoup
from yt_dlp import YoutubeDL

from .models import SearchResult

# Simplified Chinese -> Traditional/Japanese Kanji normalization for matching titles across CN/JP.
_CN_TO_JP_KANJI = str.maketrans({
    "忧": "憂", "凉": "涼", "叶": "葉", "织": "織", "见": "見", "爱": "愛",
    "泽": "澤", "樱": "櫻", "铃": "鈴", "惠": "恵", "亚": "亞", "东": "東",
    "绫": "綾", "优": "優", "华": "華", "丽": "麗", "兰": "蘭", "宫": "宮",
    "宝": "寶", "声": "声", "语": "語", "音": "音", "台": "台", "词": "詞",
    "广": "広", "播": "播", "剧": "劇", "风": "風", "云": "雲", "龙": "龍",
    "剑": "剣", "圣": "聖", "灵": "霊", "梦": "夢", "樱": "桜", "苍": "蒼",
    "遥": "遥", "真": "真", "阳": "陽", "阴": "陰", "飞": "飛", "鸟": "鳥",
    "岛": "島", "桥": "橋", "藤": "藤", "佐": "佐", "斋": "斎", "齐": "斉",
    "高": "高", "田": "田", "早": "早", "沙": "沙", "雪": "雪", "乃": "乃",
    "青": "青", "哀": "哀", "灰": "灰", "原": "原", "林": "林", "美": "美",
})

POSITIVE_KEYWORDS = (
    "ボイス集",
    "ボイスサンプル",
    "サンプルボイス",
    "文字起こし",
    "嫁コレ",
    "朗読",
    "ドラマcd",
    "モノローグ",
    "ひとりしゃべり",
    "無bgm",
    "无bgm",
    "干声",
    "纯人声",
    "公式",
    "语音集",
    "语音包",
    "语音",
    "声线",
    "台词",
    "セリフ",
    "voice lines",
    "voicelines",
    "voice sample",
    "ラジオ",
    "广播剧",
)

# Penalize music, MADs, multi-speaker collabs, and AI-cloned demos (we want real CV audio!).
NEGATIVE_KEYWORDS = (
    "歌ってみた",
    "キャラソン",
    "character song",
    "karaoke",
    "カラオケ",
    "nightcore",
    "remix",
    "dj版",
    "抖音",
    "amv",
    "mad",
    "full ver",
    "opening",
    "ending",
    "live concert",
    "歌枠",
    "ost",
    "名言集",
    "語録",
    "语录",
    "掛け合い",
    "対談",
    "コラボ",
    "洗脑循环",
    "鬼畜",
    "クイズ",
    "gpt-sovits",
    "sovits",
    "rvc",
    "ai翻唱",
    "ai语音",
    "ai克隆",
    "克隆语音",
    "语音合成",
    "智能语音",
    "训练出",
)

GENERIC_STOPWORDS = {
    "ボイス", "ボイスサンプル", "ボイス集", "セリフ", "朗読", "ラジオ", "無bgm", "无bgm",
    "语音", "语音集", "语音包", "台词", "干声", "纯人声", "素材", "声优", "cv", "the",
}

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ja,zh-CN;q=0.9,zh;q=0.8,en;q=0.7",
}


def _norm(text: str) -> str:
    return (text or "").lower().translate(_CN_TO_JP_KANJI)


def _extract_identity_terms(query: str, cv: str = "") -> list[str]:
    raw = f"{query} {cv}".strip()
    parts = [p.strip() for p in re.split(r"[\s,，/|+]+", raw) if p.strip()]
    terms: list[str] = []
    for p in parts:
        pn = _norm(p)
        if pn in GENERIC_STOPWORDS or len(pn) < 2:
            continue
        terms.append(pn)
    return terms


def compute_relevance(title: str, channel: str, identity_terms: list[str]) -> tuple[float, bool]:
    """Return (relevance_bonus, is_relevant). Rejects off-topic results (e.g. random VAs or songs)."""
    if not identity_terms:
        return 0.0, True
    hay = _norm(f"{title} {channel}")

    matched = 0
    for term in identity_terms:
        if term in hay:
            matched += 1
        elif len(term) >= 3:
            # Allow 2-char kanji/kana substring match for partial name hits (e.g. '青葉', '雪乃', '灰原')
            bigrams = [term[i : i + 2] for i in range(len(term) - 1)]
            hits = sum(1 for bg in bigrams if bg in hay)
            if hits >= max(1, len(bigrams) // 2 + 1):
                matched += 0.6

    if matched <= 0:
        return -100.0, False
    return round(min(40.0, matched * 22.0), 1), True


def score_candidate(
    title: str,
    duration: float | None,
    channel: str = "",
    identity_terms: list[str] | None = None,
    extra_rel_text: str = "",
) -> tuple[float, str, bool]:
    """Score a search candidate for VoiceStudio dry-speech suitability and topic relevance."""
    text = f"{title} {channel}".lower()
    score = 0.0
    reasons: list[str] = []

    rel_bonus, is_rel = compute_relevance(title, f"{channel} {extra_rel_text}", identity_terms or [])
    score += rel_bonus
    if not is_rel:
        reasons.append("off-topic")

    pos_hits = [kw for kw in POSITIVE_KEYWORDS if kw.lower() in text]
    neg_hits = [kw for kw in NEGATIVE_KEYWORDS if kw.lower() in text]

    if pos_hits:
        score += min(40.0, 14.0 * len(pos_hits))
        reasons.append(f"+speech({','.join(pos_hits[:3])})")
    if neg_hits:
        score -= min(65.0, 25.0 * len(neg_hits))
        reasons.append(f"-noise/AI/music({','.join(neg_hits[:2])})")

    if duration is not None:
        if 10 <= duration <= 20:
            score += 26.0
            reasons.append("exact 10-20s")
        elif 20 < duration <= 240:
            score += 22.0
            reasons.append("good 20s-4m source")
        elif 240 < duration <= 900:
            score += 14.0
            reasons.append("medium source (sliceable)")
        elif 6 <= duration < 10:
            score += 4.0
            reasons.append("short 6-10s")
        elif duration < 6:
            score -= 15.0
            reasons.append("too short <6s")
        elif duration > 2400:
            score -= 12.0
            reasons.append("very long >40m")

    return round(score, 1), "; ".join(reasons) if reasons else "general match", is_rel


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


def search_youtube(
    query: str,
    limit: int = 8,
    identity_terms: list[str] | None = None,
) -> list[SearchResult]:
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
        score, reason, is_rel = score_candidate(title, duration, channel, identity_terms)
        if not is_rel:
            continue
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


def search_bilibili(
    query: str,
    limit: int = 8,
    identity_terms: list[str] | None = None,
) -> list[SearchResult]:
    """Search Bilibili videos via web API (with buvid3 warmup) and HTML fallback."""
    results: list[SearchResult] = []
    with httpx.Client(headers=DEFAULT_HEADERS, timeout=15.0, follow_redirects=True) as client:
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
                    extra = f"{item.get('tag', '')} {item.get('description', '')}"
                    score, reason, is_rel = score_candidate(title, duration, author, identity_terms, extra)
                    if not is_rel:
                        continue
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
                    score, reason, is_rel = score_candidate(title, None, "", identity_terms)
                    if not is_rel:
                        continue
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


def build_platform_queries(subject: str, cv: str = "") -> dict[str, list[str]]:
    """Build platform-tailored queries that keep the character/CV name anchored."""
    base = subject.strip()
    cv_clean = cv.strip()
    jp_base = base.translate(_CN_TO_JP_KANJI)

    bili_queries = [
        f"{base} 语音",
        f"{base} 干声",
        f"{base} 台词",
    ]
    yt_queries = [
        f"{jp_base} ボイス集",
        f"{jp_base} セリフ",
        f"{jp_base} ボイス",
    ]
    if cv_clean:
        cv_jp = cv_clean.translate(_CN_TO_JP_KANJI)
        bili_queries.append(f"{cv_clean} 朗读 语音")
        bili_queries.append(f"{cv_clean} 事务所 语音样本")
        yt_queries.append(f"{cv_jp} 朗読")
        yt_queries.append(f"{cv_jp} ボイスサンプル")
    else:
        yt_queries.append(jp_base)
        bili_queries.append(base)

    return {"bilibili": bili_queries, "youtube": yt_queries}


def search_all(
    query: str,
    cv: str = "",
    platforms: tuple[str, ...] = ("bilibili", "youtube"),
    limit_per_platform: int = 8,
    expand_keywords: bool = True,
) -> list[SearchResult]:
    """Search across enabled platforms with strict relevance filtering."""
    identity_terms = _extract_identity_terms(query, cv)
    plat_queries = (
        build_platform_queries(query, cv)
        if expand_keywords
        else {"bilibili": [query], "youtube": [query]}
    )

    seen_urls: set[str] = set()
    all_results: list[SearchResult] = []

    if "bilibili" in platforms:
        for q in plat_queries["bilibili"]:
            try:
                for r in search_bilibili(q, limit=limit_per_platform, identity_terms=identity_terms):
                    if r.url not in seen_urls:
                        seen_urls.add(r.url)
                        all_results.append(r)
            except Exception:
                pass

    if "youtube" in platforms:
        for q in plat_queries["youtube"]:
            try:
                for r in search_youtube(q, limit=limit_per_platform, identity_terms=identity_terms):
                    if r.url not in seen_urls:
                        seen_urls.add(r.url)
                        all_results.append(r)
            except Exception:
                pass

    all_results.sort(key=lambda r: (r.score, r.view_count or 0), reverse=True)
    return all_results
