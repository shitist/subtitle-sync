# 日语歌曲字幕对轴工具

支持两种功能：为日语 MV 的中文歌词打轴，以及自动生成视频原语言字幕。字幕可导出为 SRT 或烧入视频。

以下说明适用于 **0.4.0 源码验收版**。当前可下载的 Windows 正式版仍为 0.3.6。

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

#### 校对和重算

在单文件「歌词声学对齐」模式下，选好视频、歌词与输出名称。

1. 「歌词校对」按原顺序显示日文与中文，指向行号可看源文件行号。打轴前点「查看读音」获取词典候选。数字和多音字会根据音频选读音。支持 UTF-8、带 BOM 的 UTF-16 和每行一个时间标签的 LRC。
2. 展开「读音修正」填写整句唱法，或在「更多 → 歌曲读音词表」填写 `词语=读音`。单句修正优先。首次打轴前的修改会在开始处理时使用。
3. 打轴后勾选「仅显示异常」可筛出未定位和疑似错位的句子。试听后觉得时间正确，点「标为正常」即可消除该句提示，时间保持自动。编辑时间或读音时，同一按钮变为「保存修改」。
4. 在候选时间旁点「试听」，播放原片音轨中从开始时间到结束时间的片段。每次试听按采样点截取，包含起点，不含终点。点「采用」保存该时间，或编辑开始、结束时间后点「保存修改」。Ctrl+Z 撤销，Ctrl+Y 重做。「恢复自动结果」清除该句的手改时间和单句读音修正。
   手调时间或采用候选时，若与邻句重叠，程序会保留刚调整的时间并缩短邻句。撤销时一起恢复。若邻句会因此消失，程序会提示并保留原时间。
   句首和句尾默认独立判定。单个音素缺失时，仍会评估另一端的时间。程序自动采用有足够声学证据且不与邻句冲突的边界。其他可供比较的时间会显示为复查候选。工具菜单的「启用实验对齐」额外提供重复段候选。
5. 「导入 SRT」通过行序和译文核对后保留导入时间。统一点「重新导出」生成字幕及所选视频。只改时间或译文时复用对齐结果。改过读音时自动更新受影响的句子，保留手动调整的时间。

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

- **批量处理**：在「批量处理」选目录。MV 视频按同名 `.txt` 或 `.lrc` 匹配。工具菜单可查看逐项结果、仅重试失败和取消项。缺失歌词会标记为跳过。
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

保存校对只更新校对记录。重新导出时会应用修改，读音有变化时自动更新相关时间。只改中文翻译时可复用对齐结果。需要从头运行时，使用「重新对齐」或「重新识别」。

歌词声学对齐使用固定的 Demucs 参数并核验实际音轨摘要。「工具 → 管理缓存」可查看和清理处理缓存。默认上限 4096 MiB，可以用 `SUBTITLE_CACHE_MB` 调整，设为 0 可关闭持久化音轨和窗口缓存。清理不影响模型、词典或校对文件。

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
├─ subtitle_delivery.py    输出提交、恢复与批量任务结果
├─ subtitle_media.py       时间基准、封装与编码器
├─ review_project.py       歌词预检、复核数据和 SRT 导入
├─ subtitle_review_gui.py  逐句复核、原片试听与时间编辑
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

项目代码采用 [MIT License](LICENSE)。MMS 和 TIFA 权重采用 CC BY-NC-SA 4.0；第三方代码、模型、词典和字体的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
