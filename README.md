# AI_singer · AI 声库工作室

制作、克隆、混合 AI 声线的本地工作室。以 **SoulX-Singer** 的零样本歌声合成架构为主干线,参考 **ACE Studio** 的产品化声线模型(seed 配方 + Timbre/Style 双轴混合、音高感知声码器、多语种音素表)。

## 能力

| 模块 | 功能 |
|---|---|
| **制作声线** | 数据导入 → G2P → 对齐 → F0 → 声库训练 → 导出声线 |
| **克隆声线** | 零样本(3–10 秒参考音频)与少样本微调 |
| **混合声线** | seed 配方,Timbre / Style 双轴权重,Slerp / 线性 / 注意力三种融合 |
| **演唱合成** | 歌词 + 乐谱 → 音素 → 对齐 → 流匹配声学模型 → 声码器 |
| **人声替换** | 保留原唱的音高/节奏/咬字,只替换音色 (SVC) |
| **多语种** | 中/英优先,音素表预留 8 语言,统一带语言前缀的音素标识 |

## 快速开始

```powershell
# 1. 创建并激活环境（Python 3.10+）
python -m venv .env
.\.env\Scripts\Activate.ps1        # Windows PowerShell
# source .env/bin/activate         # macOS / Linux

# 2. 安装本项目的依赖
pip install -e .

# 3. 权重放到 pretrained_models/SoulX-Singer/model.pt（见 docs/SETUP.md）

# 4. 一键启动菜单（Windows）
.\start.bat

# 或直接启动本地 Web 应用
python -m ai_singer.cli serve

# 或使用命令行
python -m ai_singer.cli info
python -m ai_singer.cli phonemes --lyric "你好 world"
```

浏览器打开 http://127.0.0.1:8765 即可使用界面。

> 注：Windows 上用 PowerShell 时请写 `.\python.exe`，直接敲 `python.exe` 会用系统 Python 而不是当前目录的环境。

## 架构

```
ai_singer/
├── config.py            全局配置(音频常量、音高量化、模型规模、路径)
├── phoneme/             音素体系
│   ├── phone_set.py     多语言统一音素表 (head / vowel / tail / misc)
│   └── g2p.py           歌词 → 音素 (中英混排)
├── audio/processing.py  mel 频谱、F0 估计与量化、重采样
├── models/              神经网络
│   ├── modules/         ConvNeXtV2 条件编码器、流匹配 DiT、声码器
│   └── soulx_singer.py  顶层模型(加载 SoulX-Singer 权重)
├── voices/library.py    声库:Voice / Seed 配方 / 双轴融合 (Slerp)
├── cloning/service.py   克隆与混合声线服务
├── training/voicebank.py 数据集与训练流水线
├── engine/synth.py      合成引擎门面
├── conversion/svc.py    人声替换 (SVC): Whisper 内容编码 + F0 条件 + 流匹配解码
├── api/server.py        FastAPI 本地后端 + 任务系统
└── cli.py               命令行
web/                     浏览器界面 (无需构建)
docs/                    架构、使用手册、借鉴来源、黑盒分析
tests/                   单元测试
tools/                   检查与实验脚本
start.bat / start.ps1     一键启动菜单
```

## 关键技术要点

- **流匹配 (Flow Matching)**:`x_t = (1-(1-σ)t)·z + t·x0`,预测速度场,余弦时间调度。
- **参考音频作为 in-context 前缀**:参考 mel 不参与加噪,直接决定音色(零样本克隆的基础)。
- **双通道控制**:乐谱 (MIDI) 控制发音最稳,旋律 (F0 曲线) 控制音高最准,两者并存。
- **音高量化**:20 音分一档,361 档,0 表示清音。
- **声线混合**:一个声线 = 一份 seed 配方;新 seed 默认双轴 0.2(是"修饰"而非"等分")。

## 文档

- [使用手册](docs/MANUAL.md)
- [架构设计](docs/ARCHITECTURE.md)
- [借鉴来源与许可证](docs/ATTRIBUTION.md)
- [ACE Studio 黑盒分析](docs/BLACKBOX_ANALYSIS.md)
- [环境搭建](docs/SETUP.md)

## 许可证

Apache-2.0。所借鉴的第三方项目各自保留其原始许可证,详见 `docs/ATTRIBUTION.md`。
