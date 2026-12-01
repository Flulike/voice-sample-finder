# Voice Sample Finder (for VoiceStudio)

面向 **VoiceStudio**（基于 OmniVoice / VoxCPM2 等本地零样本语音克隆引擎）的参考音色素材检索、**12–24s 智能切片**与台本生成工具。

## 功能特点

1. **多平台搜索**：支持同时搜索 **Bilibili** 与 **YouTube** 的台词合集、干声素材、声优广播、ボイスサンプル（Voice Sample），并根据语音关键词与时长自动打分排序（自动降权歌曲/MAD/BGM）。
2. **事务所样本抓取**：支持直接解析声优事务所官网页面（如 Mausu Promotion、I'm Enterprise）内嵌的 `.mp3`/`.wav` 官方样本。
3. **12–24s 智能语音切片**：
   - 使用 `ffmpeg silencedetect` 寻找自然停顿边界，挑选语音占比最高的 **12–24s** 连续片段（不会在句子中间硬切，正处于 VoiceStudio 零样本克隆的高质量甜点区间）。
   - 统一导出为 **单声道 24kHz 16-bit PCM WAV**，并进行 `-16 LUFS` 响度归一化与轻微低切滤波。
4. **严格对齐的台本生成**：直接对最终切好的 `.wav` 片段运行 `faster-whisper`（保证台本文字与音频 1:1 对应，避免 VoiceStudio 克隆时在句首复读多余词汇），输出 `.txt` 和 `.srt`。

## 安装与使用

前置要求：Python 3.11–3.13（推荐配合 `uv` 使用，无需额外安装系统 `ffmpeg`）。

```bash
# 安装依赖
uv sync

# 1. 启动本地 Web 界面（推荐）
uv run voice-finder ui

# 2. 命令行搜索
uv run voice-finder search "涼風青葉 高田憂希"

# 3. 命令行直接下载并切出 12-24s + 生成台本
uv run voice-finder fetch "https://www.bilibili.com/video/BV..." --name "凉风青叶"

# 4. 自定义时长区间（例如 15-30s）
uv run voice-finder fetch "https://www.youtube.com/watch?v=..." --name "雪乃" --min-sec 15 --max-sec 30 --prefer-sec 22

# 5. 自动搜索并处理排名最高的有效候选
uv run voice-finder auto "雪ノ下雪乃 早見沙織" --name "雪之下雪乃"
```
