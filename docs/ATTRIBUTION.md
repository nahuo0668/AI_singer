# 借鉴来源与许可证

本项目在设计与实现上参考了以下开源项目。**所有被借鉴的代码均按其许可证重写实现,并在源文件中注明出处。** 我们只采用 Apache-2.0、MIT、BSD 类宽松许可证的代码,不使用 GPL/AGPL 代码。

## 主要借鉴

| 项目 | 许可证 | 借鉴内容 | 本项目中的位置 |
|---|---|---|---|
| [Soul-AILab/SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer) | Apache-2.0 | 非自回归流匹配 SVS 主干、`mel2note` 帧级展开、F0 20 音分分档、参考 mel 作为 in-context 前缀、CFG + rescale、双通道(MIDI / F0)控制 | `ai_singer/models/`、`ai_singer/config.py` |
| [open-mmlab/Amphion](https://github.com/open-mmlab/Amphion) | MIT | Flow-Matching Transformer 的基本结构与余弦时间调度(经 SoulX-Singer 间接借鉴) | `models/modules/flow_matching.py` |
| [openvpi/DiffSinger](https://github.com/openvpi/DiffSinger) | MIT | 两段式声学模型 + 方差模型的参数级联思想、声库数据组织方式(`transcriptions.csv`、`ph_seq`/`ph_dur`)、风格融合与局部重取 | `training/voicebank.py` |
| [openvpi/MakeDiffSinger](https://github.com/openvpi/MakeDiffSinger) | BSD-3-Clause | 数据集构建流水线(MFA 对齐、F0 提取、方差数据集扩展) | `training/voicebank.py` |
| [Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc) | GPL-3.0 | **仅参考设计思路,未使用代码**:零样本 + 实时推理的取舍 | `docs/ARCHITECTURE.md` |
| [freds0/free-svc](https://github.com/freds0/free-svc) | MIT | 内容/音色解耦的组合方式(SPIN 内容编码 + ECAPA2 音色) | `cloning/service.py` |
| [gwx314/TechSinger](https://github.com/gwx314/TechSinger) | 见仓库 | 技巧可控的评测协议(FFE / MCD / MOS-C) | `docs/BLACKBOX_ANALYSIS.md` |
| [AaronZ345/TCSinger](https://github.com/AaronZ345/TCSinger) | MIT | UMLN 风格-内容解耦思想 | `docs/ARCHITECTURE.md` |
| [gemelo-ai/vocos](https://github.com/gemelo-ai/vocos) | MIT | 声码器结构参考 | `models/modules/vocoder.py` |
| [sharvi24/Refine_GAN](https://github.com/sharvi24/Refine_GAN) | 无许可证 | **仅参考论文思路**,未使用代码 | `models/modules/content_encoder.py::build_pitch_template` |
| [colstone/SingingVocoders](https://github.com/colstone/SingingVocoders) | MIT | RefineGAN 配置参考 | 同上 |
| [Dream-High/RMVPE](https://github.com/Dream-High/RMVPE) | Apache-2.0 | F0 提取 | `audio/processing.py` |
| [CNChTu/FCPE](https://github.com/CNChTu/FCPE) | MIT | F0 提取备选 | `audio/processing.py` |
| [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) | MIT | 音高/内容特征处理经验 | `audio/processing.py` |
| [vectominist/spin](https://github.com/vectominist/spin) | MIT | 说话人无关内容编码 | `cloning/service.py` |

## 注意事项

- **SoulX-Singer 权重**:Apache-2.0。使用时请保留其许可声明与引用。
- **ACE Studio**:闭源商业软件。本项目中关于它的内容仅为**公开文档与本地静态文件的黑盒观察**,不包含任何反编译代码或权重。详见 `BLACKBOX_ANALYSIS.md`。
- **歌声数据版权**:训练声库所用的演唱音频必须取得明确授权(含 AI 训练条款)。
