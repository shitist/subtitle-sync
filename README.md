# 日语歌曲字幕对轴工具

支持两种功能：为日语 MV 的中文歌词打轴，以及自动生成视频原语言字幕。字幕可导出为 SRT 或烧入视频。

## 下载与启动

**[下载 Windows 版 SubtitleSync-v0.5.1.exe](https://github.com/shitist/subtitle-sync/releases/download/v0.5.1/SubtitleSync-v0.5.1.exe)** · [查看发布记录](https://github.com/shitist/subtitle-sync/releases)

下载 EXE 后双击启动，无需下载源码或预装 Python。EXE 已内置 FFmpeg。

| 处理模式 | 需要提供 | 字幕语言 |
|---|---|---|
| MV 歌词打轴 | 视频、逐行对应的中日歌词 | **中文** |
| 视频自动字幕 | 视频 | 视频原语言 |

### 首次使用

选择处理模式并点击「开始处理」。程序会优先复用兼容的环境。若提示缺少组件，点击「安装并继续」，程序会自动安装独立的 Python 3.12 环境和所需组件，然后继续当前任务。也可以通过「设置 → 检查当前环境」安装。

- 歌词声学对齐（MMS＋TIFA）和 WhisperX 分别使用独立环境，按需安装。视频自动字幕与 MV 的 WhisperX 路线共用同一套环境。
- 首次使用请保持联网。模型和词典会按需下载，首次打开原片预览时会自动下载 mpv。
- 自动安装的运行环境和播放器保存在 `%LOCALAPPDATA%\SubtitleSync\runtime`，更新 EXE 后可继续使用。

<details>
<summary>从源码运行或手动配置处理环境</summary>

以下命令适用于手动配置。请先安装 Python 3.12，再在项目目录中按需选择一套环境。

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

安装后可在「设置 → 检查当前环境」中验证。GPU 运行需要匹配的 PyTorch／CTranslate2 CUDA 运行库。

</details>

## 使用方式

### MV 歌词打轴

1. 选择「MV 歌词打轴」，拖入视频和双语歌词。
2. 选择打轴方式和识别音源。音源可用原始混音或 Demucs 分离人声。
3. 选择「仅生成 SRT」或「硬字幕视频」，点击「开始处理」。硬字幕模式可选字体和字号，SRT文件会独立保留。

| 打轴方式 | 怎么对齐 | 可选辅助 |
|---|---|---|
| **歌词声学对齐（推荐）** | 日文原词直接参与 MMS＋TIFA 强制对齐，时间按行号映射到中文 | Demucs 人声分离 |
| **WhisperX** | Whisper 识别给出大致位置，WhisperX 再按日文原词精对齐 | Demucs 人声分离、VAD、画面歌词辅助（OCR） |

有完整日文原词时，推荐 MMS＋TIFA。字幕跟随实际演唱时间。如果希望字幕跟随 MV 中的歌词动画，可在「歌词校对」中手动调整。

遇到歌词里没写出的和声或即兴演唱时，程序会比较多个可能的演唱位置，必要时一起调整连续几句。连续缺词或多次重复同一句时，仍可能对到另一段。目前仍没有较好的解决办法， 是下一步优化的目标。

画面歌词辅助（OCR）仅推荐在 MV 原字幕非常清晰时使用。

#### 歌词校对

在「单文件」中选择「歌词声学对齐」，选好视频、歌词和输出位置，点击「歌词校对」。打轴后，选中歌词即可预览对应的原片画面。预览字幕沿用硬字幕的字体和字号设置。

| 想做什么 | 怎么操作 |
|---|---|
| 检查或修改读音 | 展开「读音修正」，点「查看读音」。单句可填写整句实际唱法，同一词多次出现可在「更多 → 歌曲读音词表」逐行填写，如 `目一杯=めいっぱい`。单句修正优先。 |
| 快速检查异常 | 打轴后点「仅异常」。试听后确认时间正确，点「标为正常」消除提示，保留自动时间。 |
| 比较不同时间 | 点「当前」试听现有时间，点「MMS」「TIFA」等候选试听其他时间。播放的都是原片音频，只截取所选区间。选好后点「采用」即可保存。 |
| 手调起止时间 | 修改开始或结束时间，点「试听修改」检查，再点「保存修改」。 |
| 使用已有字幕的时间 | 点「更多 → 导入 SRT」。程序核对句序和译文后导入时间。 |
| 撤销修改 | 用 Ctrl+Z 撤销、Ctrl+Y 重做。「恢复自动结果」会清除当前句的手改时间和单句读音修正。 |

手调时间或采用候选时，若与邻句重叠，程序会保留刚调整的时间并缩短邻句。撤销时一起恢复。若邻句会因此消失，程序会提示并保留原时间。

**保存后何时生效？** 首次打轴前保存的读音会在「开始处理」时使用。已有成品时，保存只更新校对记录。全部改完后点一次「重新导出」即可更新 SRT 和所选视频。只改时间或中文译文时可复用对齐结果。改过读音时会自动更新受影响的句子，保留手动调整的时间。

句首和句尾默认独立判断。需要为重复段落寻找更多候选时，可在主界面打开「设置 → 启用实验对齐」，再试听并手动采用候选。

#### 歌词格式

支持 UTF-8 或带 BOM 的 UTF-16 文本。使用 `.lrc` 时，每行最多保留一个时间标签。程序会去掉标签，按下方格式读取双语歌词并重新打轴。要保留已有时间，请使用「导入 SRT」。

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

- **批量处理**：选择视频目录。MV 按同名 `.txt` 或 `.lrc` 匹配歌词，缺少歌词时跳过该视频。点「设置 → 查看本次结果」查看每项状态，点「设置 → 仅重试失败项」重新处理失败或取消的项目。
- **导出格式**：默认 MP4。指定 MKV 或 WebM 时自动选择相应的编码器。输出前检查输入与输出路径冲突。
- **硬字幕**：字体可选 Noto Sans 中文、Noto Sans 日文或微软雅黑，可调整字号大小。

## 输出与复用

完整导出会在输出目录生成 `song_subtitled.srt`，选择硬字幕时还会生成 `song_subtitled.mp4`。两种模式都生成对齐报告。在「设置 → 打开当前对齐报告」查看，批量模式先选中视频。若有更新的草稿，报告窗口和歌词校对会打开同一份草稿。

项目数据保存在隐藏目录 `.subtitle-sync/song_subtitled/`。移到其他目录继续校对时，请连同原片、歌词和隐藏目录一起复制。旧项目可以直接打开，下次保存校对或导出时会自动收纳可识别的旧文件。

| 项目内文件 | 内容 |
|---|---|
| `alignment.json`、`delivery.json` | 对齐报告和导出清单 |
| `review.json`、`review.previous.json` | 当前和上一次保存的校对记录，包括时间、读音、词表和已确认的句子 |
| `draft/` | 当前草稿，缺行时默认暂停烧录，保留已有成品 |
| `backup/` | 最近一次正式导出替换下来的文件 |
| `whisper.json`、`speech.json`、`ocr.json` | 相应模式的识别或扫描缓存 |

重新处理时，三种选项对历史记录的处理方式不同。

- **重新对齐**：重新计算歌词时间，保留仍能匹配的手动时间和读音。原词或行序变动导致锁定冲突时，可在「歌词校对」中解除冲突记录。
- **全新对齐**：忽略旧时间、读音和缓存，从原始歌词重新计算。成功导出后，旧校对记录转入备份。
- **重新识别**：忽略已有转录缓存，重新提取音频并识别。

「设置 → 管理缓存」可查看和清理处理缓存。默认上限 4096 MiB，可以用 `SUBTITLE_CACHE_MB` 调整，设为 0 可关闭持久化音轨和窗口缓存。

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
| `--project-options options.json` | 例如 `{"experimental":true,"recompute":[25,27]}`，行号从 1 开始。局部重算需要同版本同音轨的基准报告 |
| `--job-results result.json` | 保存任务状态和逐项输出路径 |
| `--retry-results result.json` | 批量模式下只处理上次失败或取消的项目 |

退出码 0 表示成功，1 表示失败、跳过或空批次，2 表示草稿或命令行参数错误，130 表示取消。查看任务结果文件区分具体情况。

</details>

<details>
<summary>对齐流程与报告字段</summary>

- **歌词声学对齐**：日文读音转换 → MMS 整曲定位 → TIFA 局部精对齐（多句最多 24 秒、单句最多 40 秒）→ 映射到中文。首次运行按需下载 MMS、TIFA 权重和 UniDic 2025.12 书面语词典，缺失的单汉字读音由 KANJIDIC2 补充。
- **MV WhisperX**：Whisper 逐词识别 → 按识别文本定位日文歌词 → WhisperX 字符级精对齐 → 映射到中文。识别时没有找到锚点的行会与相邻行一起对齐。
- **视频自动字幕**：faster-whisper 识别 → 释放识别模型 → 按语言加载 WhisperX 对齐模型 → 分句。使用 WhisperX 3.8.6 的 41 个默认对齐语言配置。

MMS＋TIFA 报告中，`refined` 表示至少一端采纳了精对齐或独立复查结果，`coarse_only` 表示沿用粗定位。每句的 `time_sources` 分别记录显示起止时间的来源，手改端标为 `manual`。原始声学区间、复查候选、最终显示时间分别记录。MV WhisperX 报告中，`whisperx` 表示字符级对齐，`asr_anchor` 表示沿用识别锚点时间，未定位的行记为 `unresolved`。只要还有可用行就可生成草稿。视频自动字幕单独记录识别回退片段、阅读速度和过长字幕。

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

EXE 运行时，日志在程序同目录的 `logs` 中，源码运行时在项目的 `logs` 中。保留最近 10 次已结束任务的日志和当前重试清单。可以用环境变量 `SUBTITLE_SYNC_PYTHON` 指定解释器。

</details>

## 开发

### 从源码运行

安装 Python 3.12 后，在项目目录执行以下命令启动界面。处理环境可在首次使用时自动安装。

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
├─ subtitle_delivery.py    输出提交、恢复与批量任务结果
├─ subtitle_media.py       时间基准、封装与编码器
├─ review_project.py       歌词预检、复核数据和 SRT 导入
├─ subtitle_review_gui.py  逐句复核、原片试听与时间编辑
├─ review_video.py         mpv 原片预览与区间播放
├─ managed_runtime.py      播放器下载与处理环境安装
├─ alignment_cache.py      音轨校验与缓存管理
├─ runtime_doctor.py       运行环境检查
├─ backend_manifest.py     后端版本和文件清单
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

打包输出为 `dist/SubtitleSync.exe`。默认使用内置处理脚本。通过 `SUBTITLE_SYNC_BACKEND` 指向外部后端目录时，程序会校验同版本的 `backend-manifest.json`、运行文件与摘要。

`tools/regression_subtitles.py` 衡量两份 SRT 的版本差异。人工核验可用 `python tools/evaluate_review.py song.alignment.json --output labels.json` 创建独立标注表，试听后将已核验行的 `listened` 设为 true，起点和终点各填可接受的秒数区间，如 `[12.1, 12.2]`。再运行 `python tools/evaluate_review.py song.alignment.json --labels labels.json --output scores.json`。工具只计入已标注的行。

</details>

## 许可证

项目代码采用 [MIT License](LICENSE)。MMS 和 TIFA 权重采用 CC BY-NC-SA 4.0；mpv 播放器及其他第三方代码、模型、词典和字体的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
