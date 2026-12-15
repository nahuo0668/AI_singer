# AI_singer 软件使用手册

AI_singer 是一个本地运行的 AI 声库工作室，提供四类能力：

| 能力 | 做什么 | 入口 |
|---|---|---|
| **制作 AI 声线** | 数据集 → G2P → 对齐 → F0 → 训练 → 声线 | Web「训练」页 / `ai-singer dataset/train` |
| **克隆声线** | 用 3–10 秒（或更长）参考音频零样本克隆，或用数据集少样本微调 | Web「克隆」页 / `ai-singer clone` |
| **混合声线** | seed 配方 + Timbre/Style 双轴权重，做虚拟歌手 | Web「混合」页 / `ai-singer blend` |
| **人声替换 (SVC)** | 保留原唱的音高、节奏、咬字，只换音色 | Web「替换」页 / `ai-singer convert` |

---

## 1. 启动

### 一键启动菜单（推荐）

项目根目录下有：

- `start.bat`：双击即可（Windows）
- `start.ps1`：PowerShell 版本

菜单提供：启动 Web 服务并打开浏览器、查看环境信息、查看声库声线、克隆声线、混合声线、人声替换、演唱合成、停止 Web 服务。

也可以直接传参跳过菜单：

```powershell
.\start.ps1 serve      # 启动服务并打开浏览器
.\start.ps1 convert    # 人声替换（会列出声库声线供选择）
.\start.ps1 stop       # 停止服务
```

可用参数：`serve` `info` `voices` `clone` `blend` `convert` `synth` `stop`。

### 命令行启动

> **重要**：在 PowerShell 里直接敲 `python.exe` 不会使用当前目录里的程序，而是按 `PATH` 找到系统 Python（例如 `C:\Program Files\Python313\python.exe`），于是报
> `ModuleNotFoundError: No module named 'ai_singer'`。
> 请用下面的完整路径，或用 `.\python.exe` 显式指定。

```powershell
# 启动本地 Web 应用（默认 http://127.0.0.1:8765）
F:\code-chs\AI_singer\.env\python.exe -m ai_singer.cli serve

# 指定端口
F:\code-chs\AI_singer\.env\python.exe -m ai_singer.cli serve --port 9000
```

若已经进入 `.env` 目录，写成 `.\python.exe -m ai_singer.cli serve` 也可以（`.\` 表示当前目录）。

若提示 `No module named 'ai_singer'`（即使解释器正确），说明包还没装进环境，在项目根目录执行一次：

```powershell
cd F:\code-chs\AI_singer
.\.env\python.exe -m pip install -e . --no-deps --no-build-isolation
```

装好后 `ai_singer` 可从任意目录导入，并可用 `.env\Scripts\ai-singer.exe` 直接调用。

浏览器打开 `http://127.0.0.1:8765`。命令行方式不需要 Web 服务，见每节末尾的 CLI 示例。

检查环境是否就绪：

```powershell
F:\code-chs\AI_singer\.env\python.exe -m ai_singer.cli info
```

输出里应包含 `"device": "cuda"`、`"model_available": true`，以及声线数量。

---

## 2. 制作 AI 声线（训练声库）

### 2.1 准备数据

需要一个文件夹的音频（`.wav`/`.flac`）加一份 CSV 清单：

```csv
name,lyric,language
0001,小星星亮晶晶,zh
0002,春天在哪里,zh
```

- `name`：音频文件名（不含扩展名也可以）
- `lyric`：该句歌词（中文直接写汉字，英文写单词）
- `language`：可选，`zh` 或 `en`

### 2.2 导入并训练

**Web**：「训练」页 → 填写数据集名、音频文件夹、CSV 路径 → 「导入」→ 轮询任务进度 → 「训练」（可设 epochs、batch size、学习率、是否从预训练权重初始化）。
**CLI**：

```powershell
$PY = 'F:\code-chs\AI_singer\.env\python.exe'

# 导入（自动 G2P + 粗略对齐 + F0 提取）
& $PY -m ai_singer.cli dataset import --name demo --folder F:\data\wavs --metadata F:\data\meta.csv

# 查看数据集
& $PY -m ai_singer.cli dataset stats --name demo

# 训练（建议 init-from 预训练权重，收敛快得多）
& $PY -m ai_singer.cli train --dataset demo --voice MySinger --epochs 100 --batch-size 4 `
    --init-from F:\code-chs\AI_singer\pretrained_models\SoulX-Singer\model.pt
```

训练产物：`data\checkpoints\<声线名>\model.pt`，并在 `data\voices\` 注册同名声线。

### 2.3 参数建议

| 参数 | 建议 | 说明 |
|---|---|---|
| `epochs` | 50–200 | 数据少时用小值避免过拟合 |
| `batch_size` | 2–8 | 受显存限制 |
| `learning_rate` | 1e-4 | 微调时可用 5e-5 |
| `init_from` | 推荐填 | 从 SoulX-Singer 权重起步 |

---

## 3. 克隆声线

零样本克隆：给定一段参考音频，提取其 mel 作为 in-context 音色前缀，并把统计向量存为该声线的 seed。

```powershell
& $PY -m ai_singer.cli clone --name MyClone --audio F:\data\ref.wav --max-seconds 10
```

**Web**：「克隆」页 → 上传参考音频（或填本地路径）→ 填声线名 → 可先点「分析」看时长、F0 范围、是否有声音。

要点：

- 参考音频越干净越好（纯人声，无伴奏）。
- 10 秒足够；更长的素材会被截取前 `--max-seconds` 秒。
- 克隆只登记声线与参考 mel，不修改模型权重。

少样本（更强，需要数据集）：

```powershell
& $PY -m ai_singer.cli train --dataset demo --voice MyClone2 --epochs 80 `
    --init-from F:\code-chs\AI_singer\pretrained_models\SoulX-Singer\model.pt
```

---

## 4. 混合声线

一个声线 = 一份 **seed 配方**。混合声线以某个声线为基底，再加入其它 seed，每个 seed 在两条轴上加权：

- **Timbre**：音色 / 频谱身份
- **Style**：演唱技法 / 表情

新增 seed 默认两条轴都是 `0.2`，因为它是"修饰"而非"等分"。

```powershell
# 以 A 为基底建立混合声线
& $PY -m ai_singer.cli blend create --name "A x B" --base A

# 加入 seed B，分别设两条轴权重
& $PY -m ai_singer.cli blend add --name "A x B" --seed B --timbre 0.6 --style 0.3

# 调整 / 移除
& $PY -m ai_singer.cli blend set --name "A x B" --seed B --timbre 0.4
& $PY -m ai_singer.cli blend remove --name "A x B" --seed B

# 查看融合后的条件向量
& $PY -m ai_singer.cli voices condition --name "A x B"
```

融合方式（`slerp` / `lerp` / `attention`）写在声线的 `meta.blend_mode` 里，默认 `slerp`（在超球面上插值，避免音色被"冲淡"）。

---

## 5. 演唱合成（歌词 + 乐谱 → 歌声）

准备一个 JSON 乐谱：

```json
{
  "language": "zh",
  "tempo": 120,
  "notes": [
    {"pitch": 60, "duration": 0.5, "lyric": "la"},
    {"pitch": 62, "duration": 0.5, "lyric": "la"},
    {"pitch": 64, "duration": 0.5, "lyric": "la"}
  ]
}
```

`pitch` 是 MIDI 音高（60 = C4），`duration` 单位是秒。

```powershell
& $PY -m ai_singer.cli synth --voice MyClone --score score.json --out out.wav
```

可选参数：

| 参数 | 说明 |
|---|---|
| `--control melody`（默认） | 音高跟随连续 F0 曲线，更有表现力 |
| `--control score` | 音高严格跟随 MIDI 音符，发音更稳 |
| `--pitch-shift N` | 整体移调 N 个半音 |
| `--no-auto-shift` | 关闭自动把目标音高对齐到参考歌手音域 |
| `--steps N` | 扩散步数（默认 32，降低更快） |
| `--cfg X` | 引导强度（默认 3.0） |

**Web**：「合成」页 → 在钢琴卷帘上画音符、填歌词 → 选择声线 → 「演唱」。

---

## 6. 人声替换（SVC，用 AI 声线重唱现有歌曲）

保留原唱的音高、节奏与咬字，只把音色换成指定声线。

```powershell
& $PY -m ai_singer.cli convert `
    --source F:\code-chs\AI_singer\song_data\bantangzhuyi_vocals.mp3 `
    --reference F:\code-chs\AI_singer\song_data\jx11.mp3 `
    --out F:\code-chs\AI_singer\song_data\outputs\replaced.wav
```

可选参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--pitch-shift N` | 0 | 移调半音数；为 0 且未关闭自动时，按两者 F0 中位数自动决定 |
| `--no-auto-shift` | 关 | 关闭自动移调 |
| `--steps` | 32 | 扩散步数 |
| `--cfg` | 3.0 | 引导强度 |
| `--segment-seconds` | 20 | 长音频分段长度（越长越吃显存，越短衔接越多） |

`--reference` 既可以是一个音频文件路径，也可以是声库里的声线名称（含混合声线），例如：

```powershell
& $PY -m ai_singer.cli convert --source song_data\bantangzhuyi_vocals.mp3 `
    --reference "blend-jx-pgx" --out song_data\outputs\replaced_blend.wav
```

**Web**：「替换」页 → 填源人声路径，参考可在三种方式里选一种：
- 「参考声线（声库）」下拉框里选一个声库声线（克隆声线或混合声线都可以）；
- 「参考音频文件」填一个音频路径；
- 「选择文件」上传一段参考音频。

再设好移调/步数/CFG/分段 → 「开始替换」→ 在「任务」页看进度，完成后可直接播放或下载。

用声库声线做参考时，优先级为：上传文件 > 声库声线 > 文本路径。混合声线的参考 mel 由其各 seed 的参考 mel 按 timbre 权重混合而成，因此配方里 timbre 越高，音色越接近那个 seed。

要点：

- 源文件应当是**纯人声**（可用 `song_data\*_vocals.wav` 这类已分离的轨）。带伴奏会让 F0 估计和内容编码变差。
- 参考音频决定音色，10 秒左右足够；自动移调会把它对齐到源唱的音域。
- 输出为 24 kHz 单声道 WAV，长度与源一致。

---

## 7. 数据与目录

```
data/
├── voices/        声线配方（JSON，每个声线一个文件）
├── datasets/      训练数据集（transcriptions.csv + wavs/ + dataset.json）
├── checkpoints/   训练得到的模型权重
├── projects/      Web 上传与渲染产物（_uploads / _renders）
├── cache/         参考 mel 与 embedding 缓存
└── logs/
pretrained_models/SoulX-Singer/
├── model.pt       SVS 主干（约 2.69 GB）
├── model-svc.pt   人声替换模型（约 2.66 GB）
└── config.yaml
song_data/
├── jx11.mp3 … pgx33.mp3     6 段参考素材
├── bantangzhuyi_vocals.mp3  待替换的歌曲人声
└── outputs/                生成的样本与结果
```

---

## 9. 本次已生成的样本

均在 `song_data\outputs\`：

**6 个克隆声线样本**（由 6 段素材零样本克隆，各唱同一段 do-re-mi 乐句）

| 文件 | 来源素材 |
|---|---|
| `clone_jx11.wav` | `jx11.mp3` |
| `clone_jx22.wav` | `jx22.mp3` |
| `clone_jx33.wav` | `jx33.mp3` |
| `clone_pgx11.wav` | `pgx11.mp3` |
| `clone_pgx22.wav` | `pgx22.mp3` |
| `clone_pgx33.wav` | `pgx33.mp3` |

**3 个混合声线样本**

| 文件 | 配方（Timbre / Style） |
|---|---|
| `blend-jx-pgx.wav` | jx11 + pgx11 (0.5 / 0.3) |
| `blend-pgx-jx.wav` | pgx22 + jx33 (0.35 / 0.6) |
| `blend-trio.wav` | jx22 + pgx33 (0.4 / 0.2) + pgx11 (0.25 / 0.5) |

**用 AI 声线重唱 `bantangzhuyi_vocals.mp3`**（整曲 218 秒）

| 文件 | 使用的声线 | 自动移调 |
|---|---|---|
| `bantangzhuyi__voice-jx11.wav` | jx11 | +4 半音 |
| `bantangzhuyi__voice-pgx11.wav` | pgx11 | −6 半音 |
| `bantangzhuyi__blend-jx-pgx.wav` | jx11 音色（混合配方） | +4 半音 |

复现：

```powershell
& $PY tools\make_clones.py     # 6 个克隆
& $PY tools\make_blends.py     # 3 个混合
& $PY tools\make_svc.py        # 整曲替换
```

---

## 10. 常见问题

**Q：点「开始替换」后一直停在 0% / 进度不动**
A：多半是同时在跑多个替换任务。重任务（人声替换、合成、训练）现在按队列串行执行，后来的任务会显示「queued: N job(s) ahead on the accelerator」并等待，而不是一起抢 GPU（一起跑会让每个都慢上数倍，甚至显存耗尽）。整首 3–4 分钟的歌，默认 32 步大约需要 15–40 分钟，请耐心等待进度条推进。不要重复点击「开始替换」。

**Q：`参考音频不存在`**
A：参考一栏要填**音频文件路径**（如 `...\song_data\jx11.mp3`）或**声库里的声线名称**；也可以点「选择文件」上传。混合声线同样可以直接选用。

**Q：`ModuleNotFoundError: No module named 'ai_singer'`**
A：多半是用了系统 Python 而不是项目环境。用完整路径 `F:\code-chs\AI_singer\.env\python.exe`（或 `.\python.exe`）。若解释器正确仍报错，在项目根目录执行一次 `pip install -e . --no-deps`。

**Q：`[WinError 10048] 每个套接字地址只允许使用一次`**
A：端口已被占用（可能已有一个实例在运行）。换端口：`serve --port 9000`，或先关闭占用该端口的进程。

**Q：`info` 显示 `model_available: false`**
A：`pretrained_models\SoulX-Singer\model.pt` 不存在，按上文目录放好权重。

**Q：合成没声音 / 音高乱跳**
A：先确认乐谱有音符且歌词非空；音高估计偶尔会倍频误判，听感上以整段为准。`--control score` 更稳。

**Q：替换结果音色不像参考**
A：检查源是否为人声独轨、参考是否干净；可调大 `--cfg`，或换更长的参考。参考音域与源差距过大时，试着手动 `--pitch-shift`。

**Q：显存不足**
A：减小 `--segment-seconds`、`--steps` 或训练的 `batch-size`。

**Q：第一次跑替换很慢**
A：需要加载 2.66 GB 的 SVC 权重和 Whisper 内容编码器（权重已缓存在本机，首次加载后常驻内存）。

---

## 11. 环境与依赖

- 项目环境：`F:\code-chs\AI_singer\.env`（Python 3.12）
- 详细安装步骤见 [SETUP.md](SETUP.md)
- 架构说明见 [ARCHITECTURE.md](ARCHITECTURE.md)
- 借鉴来源与许可证见 [ATTRIBUTION.md](ATTRIBUTION.md)
