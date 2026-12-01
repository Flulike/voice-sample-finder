from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .audio import parse_timestamp
from .pipeline import DEFAULT_OUTPUT_ROOT, prepare_from_url
from .searcher import extract_direct_audio_links, search_all_with_warnings

app = FastAPI(title="Voice Sample Finder for VoiceStudio")


class SearchRequest(BaseModel):
    query: str
    cv: str = ""
    mode: str = "character"
    platforms: list[str] = ["bilibili", "youtube"]
    limit: int = 8
    expand_keywords: bool = True
    proxy: str | None = None


class FetchRequest(BaseModel):
    url: str
    name: str
    min_sec: float = 10.0
    max_sec: float = 20.0
    prefer_sec: float = 14.0
    start: str | None = None
    end: str | None = None
    top_k: int | None = None
    language: str | None = "ja"
    whisper_model: str = "small"
    proxy: str | None = None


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

    results, warnings = search_all_with_warnings(
        q,
        cv=req.cv.strip(),
        platforms=tuple(req.platforms),
        limit_per_platform=req.limit,
        expand_keywords=req.expand_keywords,
        mode=req.mode,
        proxy=req.proxy,
    )
    return {"results": [r.to_dict() for r in results[:24]], "warnings": warnings}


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
            start_sec=parse_timestamp(req.start),
            end_sec=parse_timestamp(req.end),
            top_k=req.top_k,
            language=lang,
            whisper_model=req.whisper_model,
            proxy=req.proxy,
        )
        return sample.to_dict()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/library")
def api_library() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    if DEFAULT_OUTPUT_ROOT.exists():
        meta_files = sorted(
            DEFAULT_OUTPUT_ROOT.glob("*/*_meta.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for meta_file in meta_files:
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                data["updated_at"] = meta_file.stat().st_mtime
                items.append(data)
            except Exception:
                continue
    return {"items": items, "output_root": str(DEFAULT_OUTPUT_ROOT)}


@app.delete("/api/library")
def api_delete_library_item(output_dir: str) -> dict[str, Any]:
    import shutil
    p = Path(output_dir).resolve()
    root = DEFAULT_OUTPUT_ROOT.resolve()
    if p == root or not p.is_relative_to(root) or not p.is_dir():
        raise HTTPException(status_code=404, detail="Directory not found")
    shutil.rmtree(p)
    return {"deleted": str(p)}


@app.get("/api/audio")
def api_audio(path: str) -> FileResponse:
    p = Path(path).resolve()
    root = DEFAULT_OUTPUT_ROOT.resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(
        p,
        media_type="audio/wav",
        filename=p.name,
        headers={"Cache-Control": "no-store"},
    )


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
  <div class="sub">专为 <strong>VoiceStudio</strong> 打造的参考音色素材检索、<strong>10–20s 连续纯干声</strong>切片与台本生成工具（连续 10s 优先于拼接 20s）</div>

  <div class="card">
    <div class="row" style="margin-bottom:10px;">
      <input id="query" type="text" placeholder="角色名（如：灰原哀 / 涼風青葉）或直接粘贴 B站/YouTube/官网链接" value="涼風青葉" />
      <input id="cvName" type="text" placeholder="声优名（可选，如：林原めぐみ / 高田憂希）" style="max-width:220px;" value="高田憂希" />
      <input id="voiceName" type="text" placeholder="保存名称（如：aoba）" style="max-width:160px;" value="凉风青叶" />
      <button id="searchBtn" onclick="doSearch()">搜索素材</button>
    </div>
    <div class="row" style="font-size:13px; color:var(--muted);">
      <label><input type="checkbox" id="platBili" checked /> Bilibili</label>
      <label><input type="checkbox" id="platYt" checked /> YouTube</label>
      <label>模式：
        <select id="searchMode" style="padding:5px 8px;">
          <option value="character" selected>角色纯语音优先（屏蔽访谈/多角色串场）</option>
          <option value="cv">声优本人朗读/事务所样本</option>
        </select>
      </label>
      <label>目标时长：<input id="minSec" type="number" value="10" style="width:58px;padding:5px 8px;" /> – <input id="maxSec" type="number" value="20" style="width:58px;padding:5px 8px;" /> 秒</label>
      <label>起始(如 2:30)：<input id="startAt" type="text" placeholder="0:00" style="width:68px;min-width:68px;padding:5px 8px;" /></label>
      <label>结束：<input id="endAt" type="text" placeholder="自动" style="width:68px;min-width:68px;padding:5px 8px;" /></label>
      <label>段数：<input id="topK" type="number" placeholder="自动" min="1" max="8" style="width:58px;padding:5px 8px;" /></label>
      <label>代理(YouTube)：<input id="proxyUrl" type="text" placeholder="如 http://127.0.0.1:7890" style="width:155px;min-width:155px;padding:5px 8px;" /></label>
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
      body: JSON.stringify({
        query: document.getElementById('query').value,
        cv: document.getElementById('cvName').value,
        mode: document.getElementById('searchMode').value,
        proxy: document.getElementById('proxyUrl').value.trim() || null,
        platforms
      })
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
        <button onclick='doFetch(${JSON.stringify(r.url)}, this)'>下载并制作 10-20s 连续纯干声 + 台本</button>
      `;
      box.appendChild(div);
    });
    const warnMsg = (data.warnings || []).length ? ` ｜ ⚠ ${data.warnings.join('；')}` : '';
    st.className = (data.warnings || []).length ? 'status err' : 'status';
    st.textContent = `找到 ${data.results.length} 条候选。${warnMsg}`;
  } catch (e) {
    st.className = 'status err'; st.textContent = '搜索出错: ' + e;
  } finally { btn.disabled = false; }
}
function fmtTime(s) {
  if (!s && s !== 0) return '0:00';
  const m = Math.floor(s / 60), r = Math.floor(s % 60);
  return `${m}:${String(r).padStart(2,'0')}`;
}
async function doFetch(url, btn, customOpts = null) {
  const st = document.getElementById('searchStatus');
  const origText = btn.textContent;
  btn.disabled = true; btn.textContent = '下载切片 + 质量评估 + Whisper 转录中...';
  st.className = 'status'; st.textContent = '正在处理音频（已缓存源视频无需重复下载）、扫描全片并生成台本...';
  try {
    const startVal = customOpts ? customOpts.start : document.getElementById('startAt').value.trim();
    const endVal = customOpts ? customOpts.end : document.getElementById('endAt').value.trim();
    const topKVal = customOpts ? 1 : document.getElementById('topK').value.trim();
    const res = await fetch('/api/fetch', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({
        url,
        name: (customOpts && customOpts.name) || document.getElementById('voiceName').value || document.getElementById('query').value,
        min_sec: Number(document.getElementById('minSec').value || 10),
        max_sec: Number(document.getElementById('maxSec').value || 20),
        prefer_sec: Math.round((Number(document.getElementById('minSec').value || 10) + Number(document.getElementById('maxSec').value || 20)) / 2),
        start: startVal || null,
        end: endVal || null,
        top_k: topKVal ? Number(topKVal) : null,
        proxy: document.getElementById('proxyUrl').value.trim() || null,
        language: document.getElementById('lang').value
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || '制作失败');
    st.textContent = `制作完成（共 ${data.clips.length} 段）！已保存至 ${data.output_dir}`;
    await loadLibrary();
  } catch (e) {
    st.className = 'status err'; st.textContent = '制作失败: ' + e.message;
  } finally {
    btn.disabled = false; btn.textContent = origText;
  }
}
async function doReslice(url, name, idx, btn) {
  const start = document.getElementById(`re_s_${idx}`).value.trim();
  const end = document.getElementById(`re_e_${idx}`).value.trim();
  if (!start) { alert('请填写起始时间，例如 2:35'); return; }
  await doFetch(url, btn, { url, name, start, end });
}
async function doDelete(outputDir) {
  await fetch(`/api/library?output_dir=${encodeURIComponent(outputDir)}`, { method: 'DELETE' });
  await loadLibrary();
}
async function loadLibrary() {
  const res = await fetch(`/api/library?t=${Date.now()}`, { cache: 'no-store' });
  const data = await res.json();
  const lib = document.getElementById('library');
  lib.innerHTML = '';
  if (!data.items.length) {
    lib.innerHTML = '<div class="meta">暂无已制作的素材。</div>'; return;
  }
  data.items.forEach((item, idx) => {
    const div = document.createElement('div');
    div.className = 'item';
    const ver = encodeURIComponent(String(item.updated_at || Date.now()));
    const clipsHtml = (item.clips || []).map(c => {
      const warnHtml = (c.warnings || []).map(w => `<div class="meta" style="color:#ffd166;">⚠ ${w}</div>`).join('');
      const f0Txt = c.median_f0_hz ? ` · 基频 ~${Math.round(c.median_f0_hz)}Hz` : '';
      const qual = `连续性 ${Math.round((c.continuity_score || 0)*100)}% (最长段 ${c.longest_run_sec || 0}s, 停顿 ${c.pause_count ?? 0}次) · 无BGM ${Math.round((c.dryness_score || 0)*100)}% · 单人 ${Math.round((c.single_speaker_score || 0)*100)}%${f0Txt}`;
      return `
      <div style="margin-top:10px; padding-top:8px; border-top:1px dashed #252b3b;">
        <div class="meta"><span class="badge">${c.label}</span> 时长: <strong>${c.duration}s</strong> (${fmtTime(c.start_sec)}–${fmtTime(c.end_sec)}) · ${qual} · 路径: <code>${c.wav_path}</code></div>
        ${warnHtml}
        <audio controls src="/api/audio?path=${encodeURIComponent(c.wav_path)}&v=${ver}"></audio>
        <div class="transcript">${c.transcript || '(未识别到文本)'}</div>
        <button class="secondary" onclick='navigator.clipboard.writeText(${JSON.stringify(c.transcript || "")})'>复制台本</button>
      </div>
    `;
    }).join('');
    div.innerHTML = `
      <div class="row" style="justify-content:space-between;">
        <div class="title">${item.name} <span class="badge ${item.platform}">${item.platform}</span></div>
        <button class="secondary" style="padding:4px 10px;font-size:12px;" onclick='doDelete(${JSON.stringify(item.output_dir)})'>删除</button>
      </div>
      <div class="meta">原片长: ${fmtDur(item.raw_duration)} · 来源: <a href="${item.source_url}" target="_blank">${item.source_title}</a></div>
      <div class="row" style="margin:8px 0; font-size:12px; color:var(--muted);">
        <span>✂️ 指定时间段重切（免重新下载）：</span>
        <input id="re_s_${idx}" type="text" placeholder="起始 如 2:35" style="width:95px;min-width:95px;padding:4px 8px;font-size:12px;" />
        <input id="re_e_${idx}" type="text" placeholder="结束 如 2:50" style="width:95px;min-width:95px;padding:4px 8px;font-size:12px;" />
        <button class="secondary" style="padding:5px 12px;font-size:12px;" onclick='doReslice(${JSON.stringify(item.source_url)}, ${JSON.stringify(item.name)}, ${idx}, this)'>重切这段</button>
      </div>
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
