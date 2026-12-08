# 日语歌曲字幕对轴工具

支持两种功能：为日语 MV 的中文歌词打轴，以及自动生成视频原语言字幕。字幕可导出为 SRT 或烧入视频。

## 下载与启动

**[下载 Windows 版 SubtitleSync-v0.3.6.exe](https://github.com/shitist/subtitle-sync/releases/download/v0.3.6/SubtitleSync-v0.3.6.exe)** · [查看发布记录](https://github.com/shitist/subtitle-sync/releases)

无需安装和解压，打开 EXE 即可使用。音频处理依赖单独安装到 Python 环境，首次使用会下载所选模型。

| 处理模式 | 需要提供 | 字幕语言 | 运行环境 |
|---|---|---|---|
| MV 歌词打轴 | 视频、逐行对应的中日歌词 | **中文** | 歌词声学对齐用 `.venv-align`；WhisperX 用 `.venv-whisperx` |
| 视频自动字幕 | 视频 | 视频原语言 | `.venv-whisperx` |

## 安装运行依赖

需要 **Python 3.12** 和 **FFmpeg**。按上表选择对应的环境。

- **使用 EXE**：从 [Release 的源码压缩包](https://github.com/shitist/subtitle-sync/releases/tag/v0.3.6) 取出所需的 `requirements-*.txt`，放到 EXE 同目录，在该目录运行下方命令。
- **使用源码**：在项目目录运行下方命令。

### 歌词声学对齐（MMS＋TIFA）

```powershell
py -3.12 -m venv .venv-align
.\.venv-align\Scripts\python.exe -X utf8 -m pip install -r requirements-align.txt
```

### WhisperX（CPU）

用于视频自动字幕，也用于 MV 歌词打轴中的 WhisperX 路线。

```powershell
py -3.12 -m venv .venv-whisperx
.\.venv-whisperx\Scripts\python.exe -X utf8 -m pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv-whisperx\Scripts\python.exe -X utf8 -m pip install -r requirements-speech.txt
```

GUI 会优先使用对应环境，缺少组件时显示安装命令。GPU 运行需要匹配的 PyTorch／CTranslate2 CUDA 运行库。

## 使用方式

### MV 歌词打轴

1. 选择「MV 歌词打轴」，拖入视频和双语歌词。
2. 选择打轴方式和识别音源。音源可用原始混音，也可用 Demucs 分离人声。
3. 只需要字幕时勾选「仅生成 SRT」；输出硬字幕视频时可选字体和字号。

| 打轴方式 | 怎么对齐 | 可选辅助 |
|---|---|---|
| **歌词声学对齐（推荐）** | 日文原词直接参与 MMS＋TIFA 强制对齐，时间按行号映射到中文 | Demucs 人声分离 |
| **WhisperX** | Whisper 识别给出大致位置，WhisperX 再按日文原词精对齐 | Demucs 人声分离、VAD、画面歌词辅助（OCR） |

有完整原词的日语 MV，推荐 MMS＋TIFA。在已测试的 MV 中，这条路线比原 Whisper Large v3 识别路线更快、对轴更准，同时模型也更轻量。

MMS＋TIFA 按演唱时间打轴；如果要跟MV的歌词动画对齐，需要另外手动调整。漏词、重叠和声、混响和重伴奏会一定程度上影响精度，目前在尽力优化中。具体参见 [release note](https://github.com/shitist/subtitle-sync/releases/tag/v0.3.4)。

画面歌词辅助（OCR）仅推荐在 MV 原字幕非常清晰时使用。

#### 歌词格式

**逐行排列**：每行写「日文＋分隔符＋中文」，分隔符用 `|` 或 Tab。

```text
世界の終わりで|在世界终结之处
生まれた光|诞生的光芒
```

**分块排列**：中文在前，日文在后，两块之间留**至少两个完整空行**。两块的非空行数必须一致。

```text
在世界终结之处
诞生的光芒


世界の終わりで
生まれた光
```

### 视频自动字幕

选择「视频自动字幕」，拖入视频，选择 Whisper 模型和识别语言后开始。默认用原始音频并启用 VAD。

### Whisper 模型怎么选

| 模型 | 适用场景 |
|---|---|
| `Large v3` | 日语歌曲、现场、背景声复杂或音质一般的视频，准确度优先 |
| `Large v3 Turbo` | 访谈、解说、Vlog 和一般视频，处理更快 |
| `Medium` | 较清晰的语音，兼顾速度和精度 |
| `Small` | 清晰单人语音、快速草稿或 CPU 环境 |

参考：[Whisper 模型表](https://github.com/openai/whisper#available-models-and-languages) · [faster-whisper 模型下载说明](https://github.com/SYSTRAN/faster-whisper#model-conversion)

### 批量处理与硬字幕

- **批量处理**：在「批量处理」选目录。MV 的视频和歌词按文件名匹配，例如 `song_a.mp4` 对应 `song_a.txt`。
- **硬字幕**：字体可选 Noto Sans 中文、Noto Sans 日文或微软雅黑，可调整字号大小。

## 输出与复用

以 `song_subtitled` 为例：

| 文件 | 内容 |
|---|---|
| `song_subtitled.srt` | 字幕文件 |
| `song_subtitled.mp4` | 烧入硬字幕的视频 |
| `song_subtitled.alignment.json` | 对轴报告；MV 模式也在这里保存对齐缓存 |
| `song_subtitled.whisper.json` | MV WhisperX 的原始识别片段和逐词时间 |
| `song_subtitled.speech.json` | 视频自动字幕的识别与对齐缓存 |
| `song_subtitled.ocr.json` | 启用画面歌词辅助后保存的扫描缓存 |

只改中文翻译时可以复用已有的对齐结果；改日文原词后重新对齐。需要从头运行时，使用「重新对齐」或「重新识别」。

## 进阶用法

<details>
<summary>命令行示例与常用参数</summary>

```powershell
# MV 单文件：MMS＋TIFA
.\.venv-align\Scripts\python.exe subtitle_sync.py --video song.mp4 --lyrics song.txt --model lyrics-mms-tifa --no-burn

# MV 单文件：WhisperX
.\.venv-whisperx\Scripts\python.exe subtitle_sync.py --video song.mp4 --lyrics song.txt --model large-v3 --no-burn

# MV 批量
.\.venv-align\Scripts\python.exe subtitle_sync.py --batch --video-dir ./videos --lyrics-dir ./lyrics --model lyrics-mms-tifa --no-burn

# 视频自动字幕：单文件 / 批量
.\.venv-whisperx\Scripts\python.exe -X utf8 subtitle_sync.py --task speech --video clip.mp4 --language auto --no-burn
.\.venv-whisperx\Scripts\python.exe -X utf8 subtitle_sync.py --task speech --batch --video-dir ./videos --language en --no-burn
```

| 参数 | 用途 |
|---|---|
| `--no-burn` | 只生成 SRT 和报告 |
| `--audio-source original` | MV 使用原始混音；默认 `vocals` 分离人声 |
| `--refresh-transcript` | 忽略已有缓存，重新对齐或识别 |
| `--no-vad` | 关闭 Whisper 的静音过滤 |
| `--ocr-assist` | MV WhisperX 启用画面歌词辅助 |
| `--min-match-score 60` | 设置 MV WhisperX 文本定位的最低相似度 |

</details>

<details>
<summary>对齐流程与报告字段</summary>

- **歌词声学对齐**：日文读音转换 → MMS 整曲定位 → TIFA 局部精对齐（多句最多 24 秒、单句最多 40 秒）→ 映射到中文。首次运行按需下载 MMS、TIFA 权重和 UniDic 2025.12 书面语词典，缺失的单汉字读音由 KANJIDIC2 补充。
- **MV WhisperX**：Whisper 逐词识别 → 按识别文本定位日文歌词 → WhisperX 字符级精对齐 → 映射到中文。识别时没有找到锚点的行会与相邻行一起对齐。
- **视频自动字幕**：faster-whisper 识别 → 释放识别模型 → 按语言加载 WhisperX 对齐模型 → 分句。使用 WhisperX 3.8.6 的 41 个默认对齐语言配置。

MMS＋TIFA 报告用 `refined` 和 `coarse_only` 标记精对齐和粗对齐的结果，单独修正的句首另有记录。MV WhisperX 报告中，`whisperx` 表示字符级对齐，`asr_anchor` 表示沿用识别锚点时间；仍缺少时间的行记为 `unresolved`，并停止输出新 SRT。视频自动字幕用 `aligned_segments` 和 `asr_segments` 分别统计两种时间来源。

</details>

<details>
<summary>运行日志与 Python 环境选择</summary>

界面显示当前阶段、进度和运行时间。`logs/` 中保存每次运行的完整输出、所选 Python、执行命令和退出码：

```text
logs/latest.log
logs/latest.json
logs/run-YYYYMMDD-HHMMSS.log
logs/run-YYYYMMDD-HHMMSS.json
```

EXE 运行时，日志在程序同目录；源码运行时，日志在项目目录。可以用环境变量 `SUBTITLE_SYNC_PYTHON` 指定解释器。

</details>

## 开发

### 从源码运行

安装所选路线的运行环境后，在项目目录执行：

```powershell
py -3.12 -m venv .venv-gui
.\.venv-gui\Scripts\python.exe -m pip install -r requirements-gui.txt
.\.venv-gui\Scripts\python.exe subtitle_sync_gui.py
```

<details>
<summary>项目结构</summary>

```text
Subtitle-tool/
├─ subtitle_sync.py        命令行入口与核心处理
├─ subtitle_sync_gui.py    PySide6 图形界面
├─ subtitle_style.py       字体预设与硬字幕样式
├─ asr_models.py            Whisper 模型目录
├─ speech_catalog.py       语言与对齐模型目录
├─ speech_subtitles.py     视频自动字幕
├─ mv_whisperx.py          MV 的 WhisperX 路线
├─ lyric_alignment/        MMS＋TIFA 对齐、模型资源与输出
├─ assets/fonts/           Noto Sans CJK 字体与许可
├─ requirements*.txt      GUI 和各条路线的依赖
├─ build.spec              PyInstaller 打包配置
├─ tests/                  对齐、缓存和界面测试
├─ tools/                  转录和歌词打轴评测
├─ dist/                   EXE 输出目录，不提交到 Git
├─ LICENSE                 项目许可证
└─ THIRD_PARTY_NOTICES.md  第三方许可
```

</details>

<details>
<summary>打包和测试</summary>

```powershell
.\.venv-gui\Scripts\python.exe -m PyInstaller build.spec
python -m unittest discover -s tests -v
```

打包输出为 `dist/SubtitleSync.exe`。EXE 内置 PySide6、处理脚本、字体和许可文件，音频处理使用独立 Python 环境。外置核心脚本时请同步其处理模块和共用模块。

</details>

## 许可证

项目代码采用 [MIT License](LICENSE)。MMS 和 TIFA 权重采用 CC BY-NC-SA 4.0；第三方代码、模型、词典和字体的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
