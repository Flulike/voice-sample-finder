from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .pipeline import DEFAULT_OUTPUT_ROOT, prepare_from_url
from .searcher import extract_direct_audio_links, search_all

app = FastAPI(title="Voice Sample Finder for VoiceStudio")


class SearchRequest(BaseModel):
    query: str
    platforms: list[str] = ["bilibili", "youtube"]
    limit: int = 8
    expand_keywords: bool = True


class FetchRequest(BaseModel):
    url: str
    name: str
    min_sec: float = 12.0
    max_sec: float = 24.0
    prefer_sec: float = 18.0
    language: str | None = "ja"
    whisper_model: str = "small"


@app.post("/api/search")
def api_search(req: SearchRequest) -> dict[str, Any]:
    q = req.query.strip()
    if q.startswith("http://") or q.startswith("https://"):
        if any(host in q for host in ("bilibili.com", "youtube.com", "youtu.be", "nicovideo.jp")):
            return {
                "results": [
                    {
                        "platform": "direct_url",
                        "title": q,
                        "url": q,
                        "duration": None,
                        "channel": "",
                        "score": 50.0,
                        "reason": "Direct video URL",
                    }
                ]
            }
        links = extract_direct_audio_links(q)
        return {"results": [r.to_dict() for r in links]}

    results = search_all(
        q,
        platforms=tuple(req.platforms),
        limit_per_platform=req.limit,
        expand_keywords=req.expand_keywords,
    )
    return {"results": [r.to_dict() for r in results[:24]]}


@app.post("/api/fetch")
def api_fetch(req: FetchRequest) -> dict[str, Any]:
    try:
        lang = None if (req.language is None or req.language == "auto") else req.language
        sample = prepare_from_url(
            url=req.url.strip(),
            name=req.name.strip(),
            output_root=DEFAULT_OUTPUT_ROOT,
            min_sec=req.min_sec,
            max_sec=req.max_sec,
            prefer_sec=req.prefer_sec,
            language=lang,
            whisper_model=req.whisper_model,
        )
        return sample.to_dict()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/library")
def api_library() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    if DEFAULT_OUTPUT_ROOT.exists():
        for meta_file in sorted(DEFAULT_OUTPUT_ROOT.glob("*/*_meta.json"), reverse=True):
            try:
                items.append(json.loads(meta_file.read_text(encoding="utf-8")))
            except Exception:
                continue
    return {"items": items, "output_root": str(DEFAULT_OUTPUT_ROOT)}


@app.get("/api/audio")
def api_audio(path: str) -> FileResponse:
    p = Path(path).resolve()
    root = DEFAULT_OUTPUT_ROOT.resolve()
    if not str(p).startswith(str(root)) or not p.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(p, media_type="audio/wav", filename=p.name)


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Voice Sample Finder · VoiceStudio 素材助手</title>
  <style>
    :root { --bg:#0f1117; --card:#181b24; --border:#2a2f3d; --text:#eef1f7; --muted:#9aa3b2; --accent:#e05a8d; --accent2:#5b8cff; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--text); }
    .wrap { max-width: 1080px; margin: 0 auto; padding: 28px 20px 60px; }
    h1 { margin: 0 0 6px; font-size: 24px; }
    .sub { color: var(--muted); font-size: 14px; margin-bottom: 24px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 18px; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    input, select { background: #10131a; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 14px; }
    input[type="text"] { flex: 1; min-width: 240px; }
    button { background: var(--accent); color: #fff; border: none; border-radius: 8px; padding: 10px 16px; font-size: 14px; font-weight: 600; cursor: pointer; }
    button.secondary { background: #262c3a; }
    button:disabled { opacity: 0.5; cursor: wait; }
    .badge { display:inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #252b3b; color: #b9c4d8; margin-right: 6px; }
    .badge.bilibili { background:#2a1b28; color:#ff7eb6; }
    .badge.youtube { background:#2b191c; color:#ff7070; }
    .item { border-top: 1px solid var(--border); padding: 14px 0; }
    .item:first-child { border-top: none; padding-top: 0; }
    .title { font-weight: 600; margin-bottom: 6px; }
    .meta { font-size: 12px; color: var(--muted); margin-bottom: 8px; }
    .transcript { background: #10131a; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 13px; line-height: 1.6; white-space: pre-wrap; margin: 8px 0; }
    audio { width: 100%; height: 36px; margin: 6px 0; }
    .status { font-size: 13px; color: #7cd992; margin-top: 10px; }
    .err { color: #ff7b7b; }
    a { color: var(--accent2); text-decoration: none; }
  </style>
</head>
<body>
<div class="wrap">
  <h1>Voice Sample Finder</h1>
  <div class="sub">专为 <strong>VoiceStudio</strong> 打造的参考音色素材检索、12–24s 智能切片与台本生成工具</div>

  <div class="card">
    <div class="row" style="margin-bottom:10px;">
      <input id="query" type="text" placeholder="输入角色/声优（如：涼風青葉 高田憂希）或直接粘贴 B站/YouTube/官网链接" value="涼風青葉 高田憂希" />
      <input id="voiceName" type="text" placeholder="保存名称（如：aoba）" style="max-width:180px;" value="凉风青叶_高田忧希" />
      <button id="searchBtn" onclick="doSearch()">搜索素材</button>
    </div>
    <div class="row" style="font-size:13px; color:var(--muted);">
      <label><input type="checkbox" id="platBili" checked /> Bilibili</label>
      <label><input type="checkbox" id="platYt" checked /> YouTube</label>
      <label>目标时长：<input id="minSec" type="number" value="12" style="width:68px;padding:5px 8px;" /> – <input id="maxSec" type="number" value="24" style="width:68px;padding:5px 8px;" /> 秒</label>
      <label>语言：
        <select id="lang" style="padding:5px 8px;">
          <option value="ja" selected>日语 (ja)</option>
          <option value="zh">中文 (zh)</option>
          <option value="en">英语 (en)</option>
          <option value="auto">自动检测</option>
        </select>
      </label>
    </div>
    <div id="searchStatus" class="status"></div>
  </div>

  <div id="resultsCard" class="card" style="display:none;">
    <h3 style="margin-top:0;">候选视频 / 音频</h3>
    <div id="results"></div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between; margin-bottom:8px;">
      <h3 style="margin:0;">已制作完成的 VoiceStudio 素材库</h3>
      <button class="secondary" onclick="loadLibrary()">刷新</button>
    </div>
    <div id="library"></div>
  </div>
</div>

<script>
function fmtDur(s) {
  if (!s && s !== 0) return '未知时长';
  const m = Math.floor(s / 60), r = Math.round(s % 60);
  return `${m}:${String(r).padStart(2,'0')} (${Math.round(s)}s)`;
}
async function doSearch() {
  const btn = document.getElementById('searchBtn');
  const st = document.getElementById('searchStatus');
  btn.disabled = true; st.className = 'status'; st.textContent = '正在搜索 Bilibili / YouTube...';
  const platforms = [];
  if (document.getElementById('platBili').checked) platforms.push('bilibili');
  if (document.getElementById('platYt').checked) platforms.push('youtube');
  try {
    const res = await fetch('/api/search', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ query: document.getElementById('query').value, platforms })
    });
    const data = await res.json();
    const box = document.getElementById('results');
    box.innerHTML = '';
    document.getElementById('resultsCard').style.display = 'block';
    if (!data.results.length) {
      box.innerHTML = '<div class="meta">未找到结果，请换关键词或直接粘贴链接。</div>';
    }
    data.results.forEach((r, idx) => {
      const div = document.createElement('div');
      div.className = 'item';
      div.innerHTML = `
        <div class="title"><span class="badge ${r.platform}">${r.platform}</span>${r.title}</div>
        <div class="meta">评分: ${r.score} · 时长: ${fmtDur(r.duration)} · UP主/频道: ${r.channel || '-'} · 特征: ${r.reason} · <a href="${r.url}" target="_blank">打开原链接</a></div>
        <button onclick='doFetch(${JSON.stringify(r.url)}, this)'>下载并制作 12-24s 素材 + 台本</button>
      `;
      box.appendChild(div);
    });
    st.textContent = `找到 ${data.results.length} 条候选。`;
  } catch (e) {
    st.className = 'status err'; st.textContent = '搜索出错: ' + e;
  } finally { btn.disabled = false; }
}
async function doFetch(url, btn) {
  const st = document.getElementById('searchStatus');
  btn.disabled = true; btn.textContent = '下载切片 + Whisper 转录中...';
  st.className = 'status'; st.textContent = '正在下载音频、检测语音区间并生成台本（首次运行需下载 Whisper 模型，请稍候）...';
  try {
    const res = await fetch('/api/fetch', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({
        url,
        name: document.getElementById('voiceName').value || document.getElementById('query').value,
        min_sec: Number(document.getElementById('minSec').value || 12),
        max_sec: Number(document.getElementById('maxSec').value || 24),
        prefer_sec: Math.round((Number(document.getElementById('minSec').value || 12) + Number(document.getElementById('maxSec').value || 24)) / 2),
        language: document.getElementById('lang').value
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || '制作失败');
    st.textContent = `制作完成！已保存至 ${data.output_dir}`;
    await loadLibrary();
  } catch (e) {
    st.className = 'status err'; st.textContent = '制作失败: ' + e.message;
  } finally {
    btn.disabled = false; btn.textContent = '下载并制作 12-24s 素材 + 台本';
  }
}
async function loadLibrary() {
  const res = await fetch('/api/library');
  const data = await res.json();
  const lib = document.getElementById('library');
  lib.innerHTML = '';
  if (!data.items.length) {
    lib.innerHTML = '<div class="meta">暂无已制作的素材。</div>'; return;
  }
  data.items.forEach(item => {
    const div = document.createElement('div');
    div.className = 'item';
    const clipsHtml = (item.clips || []).map(c => `
      <div style="margin-top:10px;">
        <div class="meta"><span class="badge">${c.label}</span> 时长: <strong>${c.duration}s</strong> (片段 ${c.start_sec}s–${c.end_sec}s, 语音占比 ${Math.round(c.speech_ratio*100)}%) · 路径: <code>${c.wav_path}</code></div>
        <audio controls src="/api/audio?path=${encodeURIComponent(c.wav_path)}"></audio>
        <div class="transcript">${c.transcript || '(未识别到文本)'}</div>
        <button class="secondary" onclick='navigator.clipboard.writeText(${JSON.stringify(c.transcript || "")})'>复制台本</button>
      </div>
    `).join('');
    div.innerHTML = `
      <div class="title">${item.name} <span class="badge ${item.platform}">${item.platform}</span></div>
      <div class="meta">来源: <a href="${item.source_url}" target="_blank">${item.source_title}</a></div>
      ${clipsHtml}
    `;
    lib.appendChild(div);
  });
}
loadLibrary();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(HTML_PAGE)
