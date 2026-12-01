from __future__ import annotations

import html as html_lib
import os
import re
from urllib.parse import quote, urljoin

import httpx
from bs4 import BeautifulSoup
from yt_dlp import YoutubeDL

from .models import SearchResult

# Simplified Chinese -> Traditional/Japanese Kanji normalization for matching titles across CN/JP.
_CN_TO_JP_MAP = {
    "忧": "憂", "凉": "涼", "叶": "葉", "织": "織", "见": "見", "爱": "愛",
    "泽": "澤", "樱": "櫻", "铃": "鈴", "惠": "恵", "亚": "亞", "东": "東",
    "绫": "綾", "优": "優", "华": "華", "丽": "麗", "兰": "蘭", "宫": "宮",
    "宝": "寶", "声": "声", "语": "語", "音": "音", "台": "台", "词": "詞",
    "广": "広", "播": "播", "剧": "劇", "风": "風", "云": "雲", "龙": "龍",
    "剑": "剣", "圣": "聖", "灵": "霊", "梦": "夢", "苍": "蒼",
    "遥": "遥", "真": "真", "阳": "陽", "阴": "陰", "飞": "飛", "鸟": "鳥",
    "岛": "島", "桥": "橋", "藤": "藤", "佐": "佐", "斋": "斎", "齐": "斉",
    "高": "高", "田": "田", "早": "早", "沙": "沙", "雪": "雪", "乃": "乃",
    "青": "青", "哀": "哀", "灰": "灰", "原": "原", "林": "林", "美": "美",
}
_CN_TO_JP_KANJI = str.maketrans(_CN_TO_JP_MAP)
_JP_TO_CN_KANJI = str.maketrans({v: k for k, v in _CN_TO_JP_MAP.items() if k != v} | {"桜": "樱", "恵": "惠", "沢": "泽"})


def resolve_proxy(proxy: str | None = None) -> str | None:
    p = (proxy or "").strip()
    if p:
        return p
    return os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy") or None

# High-purity solo character / narration / game-bank sources.
POSITIVE_KEYWORDS = (
    "ボイス集",
    "ボイスサンプル",
    "サンプルボイス",
    "嫁コレ",
    "朗読",
    "モノローグ",
    "無bgm",
    "无bgm",
    "bgmなし",
    "干声",
    "纯人声",
    "公式app",
    "公式アプリ",
    "アプリ",
    "语音集",
    "语音包",
    "语音",
    "声线",
    "台词",
    "セリフ",
    "voice lines",
    "voicelines",
    "voice sample",
    "voice collection",
    "キラキラ",
    "ファンタジア",
    "乖離性",
    "白猫",
    "プリコネ",
    "ブルアカ",
    "崩壊",
    "崩铁",
    "原神",
    "fgo",
)

# Strictly penalize talk shows, interviews, multi-speaker casts, music, and AI-cloned demos.
INTERVIEW_OR_MULTI_KEYWORDS = (
    "文字起こし",
    "文字おこし",
    "文字で楽しむ",
    "ラジオ",
    "广播",
    "生放送",
    "雑談",
    "トーク",
    "インタビュー",
    "interview",
    "語る",
    "裏話",
    "裏役",
    "掛け合い",
    "対談",
    "コラボ",
    "質問",
    "イベント",
    "舞台挨拶",
    "现场",
    "访谈",
    "谈话",
    "综艺",
    "声优进化史",
    "配过哪些角色",
    "演じたキャラクター",
    "演じている",
    "same voice",
)

NOISE_OR_AI_KEYWORDS = (
    "歌ってみた",
    "キャラソン",
    "角色歌",
    "角色曲",
    "ソロver",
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


def _extract_terms(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"[\s,，/|+]+", text.strip()) if p.strip()]
    terms: list[str] = []
    for p in parts:
        pn = _norm(p)
        if pn in GENERIC_STOPWORDS or len(pn) < 2:
            continue
        terms.append(pn)
    return terms


def _term_match_strength(hay: str, terms: list[str]) -> float:
    score = 0.0
    for term in terms:
        if term in hay:
            score += 1.0
        elif len(term) >= 3:
            bigrams = [term[i : i + 2] for i in range(len(term) - 1)]
            hits = sum(1 for bg in bigrams if bg in hay)
            if hits >= max(1, len(bigrams) // 2 + 1):
                score += 0.65
    return score


def compute_relevance(
    title: str,
    channel: str,
    char_terms: list[str],
    cv_terms: list[str],
    extra_rel_text: str = "",
    mode: str = "character",
) -> tuple[float, bool]:
    """Ensure results actually belong to the requested character (or CV solo samples)."""
    hay = _norm(f"{title} {channel} {extra_rel_text}")
    title_norm = _norm(title)

    char_hit = _term_match_strength(hay, char_terms) if char_terms else 0.0
    cv_hit = _term_match_strength(hay, cv_terms) if cv_terms else 0.0

    if mode == "cv":
        # CV-focused mode: must match CV (or character)
        if cv_terms and cv_hit <= 0 and char_hit <= 0:
            return -100.0, False
        return round(min(40.0, cv_hit * 25.0 + char_hit * 15.0), 1), True

    # Character-focused mode (default):
    if char_terms:
        is_pure_cv_solo = cv_hit > 0 and any(
            k in title_norm for k in ("ボイスサンプル", "サンプルボイス", "朗読", "事务所", "事務所")
        )
        if char_hit <= 0 and not is_pure_cv_solo:
            # Reject videos that only talk about the CV's *other* roles (e.g. EVA/Jujutsu when asking for Haibara)
            return -100.0, False
        bonus = char_hit * 30.0 + cv_hit * 10.0
        if char_hit <= 0 and is_pure_cv_solo:
            bonus -= 10.0
        return round(min(45.0, bonus), 1), True

    if cv_terms and cv_hit <= 0:
        return -100.0, False
    return round(min(40.0, cv_hit * 25.0), 1), True


def score_candidate(
    title: str,
    duration: float | None,
    channel: str = "",
    char_terms: list[str] | None = None,
    cv_terms: list[str] | None = None,
    extra_rel_text: str = "",
    mode: str = "character",
) -> tuple[float, str, bool]:
    """Score a search candidate for VoiceStudio dry solo character voice suitability."""
    text = f"{title} {channel}".lower()
    score = 0.0
    reasons: list[str] = []

    rel_bonus, is_rel = compute_relevance(
        title, channel, char_terms or [], cv_terms or [], extra_rel_text, mode=mode
    )
    score += rel_bonus
    if not is_rel:
        reasons.append("off-topic")

    pos_hits = [kw for kw in POSITIVE_KEYWORDS if kw.lower() in text]
    talk_hits = [kw for kw in INTERVIEW_OR_MULTI_KEYWORDS if kw.lower() in text]
    noise_hits = [kw for kw in NOISE_OR_AI_KEYWORDS if kw.lower() in text]

    # Detect multi-speaker title markers like '＆', '×', 'vs'
    if any(sep in title for sep in ("＆", "&", "×", " vs ", " VS ")):
        talk_hits.append("multi-cast")

    if pos_hits:
        score += min(42.0, 15.0 * len(pos_hits))
        reasons.append(f"+voice({','.join(pos_hits[:3])})")
    if talk_hits:
        score -= min(75.0, 42.0 + 15.0 * (len(talk_hits) - 1))
        reasons.append(f"-talk/multi({','.join(talk_hits[:2])})")
    if noise_hits:
        score -= min(95.0, 48.0 * len(noise_hits))
        reasons.append(f"-noise/AI({','.join(noise_hits[:2])})")

    if duration is not None:
        if 10 <= duration <= 20:
            score += 24.0
            reasons.append("10-20s")
        elif 20 < duration <= 240:
            score += 22.0
            reasons.append("20s-4m source")
        elif 240 < duration <= 900:
            score += 14.0
            reasons.append("4-15m source")
        elif 6 <= duration < 10:
            score += 4.0
            reasons.append("6-10s")
        elif duration < 6:
            score -= 15.0
            reasons.append("<6s")
        elif duration > 2400:
            score -= 15.0
            reasons.append(">40m")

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
    char_terms: list[str] | None = None,
    cv_terms: list[str] | None = None,
    mode: str = "character",
    proxy: str | None = None,
) -> list[SearchResult]:
    """Search YouTube via yt-dlp flat extraction."""
    ydl_opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        "socket_timeout": 12,
    }
    eff_proxy = resolve_proxy(proxy)
    if eff_proxy:
        ydl_opts["proxy"] = eff_proxy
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
        score, reason, is_rel = score_candidate(
            title, duration, channel, char_terms, cv_terms, mode=mode
        )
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
    char_terms: list[str] | None = None,
    cv_terms: list[str] | None = None,
    mode: str = "character",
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
                    score, reason, is_rel = score_candidate(
                        title, duration, author, char_terms, cv_terms, extra, mode=mode
                    )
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
                    score, reason, is_rel = score_candidate(
                        title, None, "", char_terms, cv_terms, mode=mode
                    )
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


def build_platform_queries(subject: str, cv: str = "", mode: str = "character") -> dict[str, list[str]]:
    """Build platform-tailored queries focusing on clean game/app voice banks & solo readings."""
    base = subject.strip()
    cv_clean = cv.strip()
    cn_base = base.translate(_JP_TO_CN_KANJI)
    cn_cv = cv_clean.translate(_JP_TO_CN_KANJI)
    jp_base = base.translate(_CN_TO_JP_KANJI)
    cv_jp = cv_clean.translate(_CN_TO_JP_KANJI)

    if mode == "cv" and (cv_clean or base):
        target_cn = cn_cv or cn_base
        target_jp = cv_jp or jp_base
        return {
            "bilibili": [f"{target_cn} 事务所 语音样本", f"{target_cn} 朗读 无BGM", f"{target_cn} 自我介绍"],
            "youtube": [f"{target_jp} ボイスサンプル", f"{target_jp} 朗読", f"{target_jp} 事務所 サンプルボイス"],
        }

    bili_queries = [
        f"{cn_base} 语音包",
        f"{cn_base} 官方语音",
        f"{cn_base} 干声",
        f"{cn_base} 语音",
    ]
    yt_queries = [
        f"{jp_base} ボイス集",
        f"{jp_base} 嫁コレ",
        f"{jp_base} アプリ ボイス",
        f"{jp_base} ボイス",
    ]
    if cv_clean:
        bili_queries.append(f"{cn_cv} 事务所 语音样本")
        yt_queries.append(f"{cv_jp} 朗読")
    return {"bilibili": bili_queries, "youtube": yt_queries}


def search_all_with_warnings(
    query: str,
    cv: str = "",
    platforms: tuple[str, ...] = ("bilibili", "youtube"),
    limit_per_platform: int = 8,
    expand_keywords: bool = True,
    mode: str = "character",
    proxy: str | None = None,
) -> tuple[list[SearchResult], list[str]]:
    """Search across enabled platforms and return (results, platform_warnings)."""
    char_terms = _extract_terms(query)
    cv_terms = _extract_terms(cv)
    plat_queries = (
        build_platform_queries(query, cv, mode=mode)
        if expand_keywords
        else {"bilibili": [query.translate(_JP_TO_CN_KANJI)], "youtube": [query.translate(_CN_TO_JP_KANJI)]}
    )

    seen_urls: set[str] = set()
    bili_results: list[SearchResult] = []
    yt_results: list[SearchResult] = []
    warnings: list[str] = []
    bili_err: str | None = None
    yt_err: str | None = None

    if "bilibili" in platforms:
        for q in plat_queries["bilibili"]:
            try:
                for r in search_bilibili(q, limit=limit_per_platform, char_terms=char_terms, cv_terms=cv_terms, mode=mode):
                    if r.url not in seen_urls:
                        seen_urls.add(r.url)
                        bili_results.append(r)
            except Exception as exc:
                bili_err = str(exc)

    if "youtube" in platforms:
        for q in plat_queries["youtube"]:
            try:
                for r in search_youtube(
                    q, limit=limit_per_platform, char_terms=char_terms, cv_terms=cv_terms, mode=mode, proxy=proxy
                ):
                    if r.url not in seen_urls:
                        seen_urls.add(r.url)
                        yt_results.append(r)
            except Exception as exc:
                yt_err = str(exc)
                # Don't repeat slow timeouts 4 times if first YouTube query failed to connect
                if not yt_results and any(k in yt_err.lower() for k in ("timed out", "connection", "proxy", "errno", "ssl")):
                    break

    if "youtube" in platforms and yt_err and not yt_results:
        warnings.append(
            f"YouTube 搜索失败（如在国内网络，请填写代理如 http://127.0.0.1:7890）：{yt_err[:120]}"
        )
    if "bilibili" in platforms and bili_err and not bili_results:
        warnings.append(f"Bilibili 搜索失败：{bili_err[:120]}")

    bili_results.sort(key=lambda r: (r.score, r.view_count or 0), reverse=True)
    yt_results.sort(key=lambda r: (r.score, r.view_count or 0), reverse=True)

    combined = bili_results + yt_results
    combined.sort(key=lambda r: (r.score, r.view_count or 0), reverse=True)
    return combined, warnings


def search_all(
    query: str,
    cv: str = "",
    platforms: tuple[str, ...] = ("bilibili", "youtube"),
    limit_per_platform: int = 8,
    expand_keywords: bool = True,
    mode: str = "character",
    proxy: str | None = None,
) -> list[SearchResult]:
    results, _ = search_all_with_warnings(
        query, cv=cv, platforms=platforms, limit_per_platform=limit_per_platform,
        expand_keywords=expand_keywords, mode=mode, proxy=proxy,
    )
    return results
