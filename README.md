# Voice Sample Finder (for VoiceStudio)

面向 **VoiceStudio**（基于 OmniVoice / VoxCPM2 等本地零样本语音克隆引擎）的参考音色素材检索、**10–20s 连续纯干声切片**与台本生成工具。

## 功能特点

1. **多平台搜索**：支持同时搜索 **Bilibili** 与 **YouTube** 的声优广播、朗读、独白、无 BGM 语音素材与ボイスサンプル，优先推荐单人、无背景音乐的源音频。
2. **事务所样本抓取**：支持直接解析声优事务所官网页面内嵌的 `.mp3`/`.wav` 官方样本。
3. **10–20s 连续纯干声筛选（连续 10s > 拼接 20s）**：
   - 使用自适应语音能量分段与频谱突变检测，严格优先选取**无剪辑拼接、无长停顿的单段连续发言**。
   - 内置 **无 BGM 纯净度评估**（微停顿动态范围 + 频段人声集中度）与 **单人声线纯度评估**（基频 F0 稳定性与男女声混入检测），并自动给出质量告警。
   - 统一导出为 **单声道 24kHz 16-bit PCM WAV**，并进行 `-16 LUFS` 响度归一化与低切滤波。
4. **严格对齐的台本生成**：直接对最终切好的 `.wav` 片段运行 `faster-whisper`（保证台本文字与音频 1:1 对应），输出 `.txt` 和 `.srt`。

## 安装与使用

前置要求：Python 3.11–3.13（推荐配合 `uv` 使用，无需额外安装系统 `ffmpeg`）。

```bash
# 安装依赖
uv sync

# 1. 启动本地 Web 界面（推荐）
uv run voice-finder ui

# 2. 命令行搜索（推荐同时传入角色名与声优名）
uv run voice-finder search "灰原哀" --cv "林原めぐみ"

# 3. 自动搜索并从多个候选中挑选最连续、无BGM的 10-20s 片段
uv run voice-finder auto "雪ノ下雪乃" --cv "早見沙織" --name "雪之下雪乃"

# 4. 指定链接直接下载并切出 10-20s（超过 60s 的长视频自动挑出 3 段不同位置候选）
uv run voice-finder fetch "https://www.bilibili.com/video/BV..." --name "灰原哀"

# 5. 长视频跳过开头或指定精确时间段（如只要 2:35-2:50 这一段，且有本地缓存免重下）
uv run voice-finder fetch "https://www.bilibili.com/video/BV..." --name "灰原哀" --start 2:35 --end 2:50
```
