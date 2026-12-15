# 架构设计 · AI_singer

## 1. 设计目标

1. **三类声线能力共用一套主干**:制作、克隆、混合都产出同一形态的"声线条件",合成时只走一条推理路径。
2. **可控性是一等公民**:音高、时长、音素、技巧参数都是显式条件,而不是训练中涌现的隐变量。
3. **单机可跑**:消费级 GPU(本机 RTX 5000 Ada Laptop / 16 GB)即可推理与微调。
4. **许可证干净**:仅借鉴 Apache-2.0 / MIT 实现,不引入 GPL 代码。

## 2. 分层结构

```
┌──────────────────────────────────────────────────────────────┐
│ 表现层   web/ (HTML+CSS+vanilla JS) │ cli.py │ api/server.py    │
├──────────────────────────────────────────────────────────────┤
│ 应用层   engine/synth.py  cloning/service.py  training/voicebank│
├──────────────────────────────────────────────────────────────┤
│ 领域层   voices/library.py   phoneme/phone_set.py  g2p.py       │
├──────────────────────────────────────────────────────────────┤
│ 模型层   models/soulx_singer.py  modules/{content_encoder,      │
│          flow_matching, vocoder}.py                             │
├──────────────────────────────────────────────────────────────┤
│ 基础层   audio/processing.py   config.py                        │
└──────────────────────────────────────────────────────────────┘
```

数据流(演唱合成):

```
歌词 + 乐谱
   │  phoneme/g2p.py            (中英混排 → 音素序列)
   ▼
音素序列 + 语言 ID
   │  engine/synth.py::plan    (per-note 切分, mel2note 对齐图)
   ▼
(mel2note, note_pitch, note_type, f0)
   │  models/modules/content_encoder.py  (嵌入求和 → ConvNeXtV2 → 帧级展开)
   ▼
帧级条件 (B, T, D)  ────────────────┐
   │  models/modules/flow_matching.py│  流匹配 ODE 积分 (Euler, 32 步)
   ▼                                │  CFG + rescale
mel (B, 128, T)                      │
   │  models/modules/vocoder.py      │
   ▼                                ▼
波形
```

## 3. 声线数据结构

一个声线就是一份 **seed 配方**:

```json
{
  "name": "Luna x Stella",
  "model": "SoulX-Singer",
  "language": "zh",
  "kind": "blended",
  "seeds": [
    { "ref": "seed:1001", "name": "Luna",   "timbre": 1.0, "style": 1.0, "link": false },
    { "ref": "seed:1002", "name": "Stella", "timbre": 0.6, "style": 0.2, "link": false }
  ]
}
```

- 单声线 = 1 个 seed,双轴权重均为 1。
- 混合声线 = 多个 seed,各自带 `timbre` / `style` 权重。
- `link: true` 时 Style 跟随 Timbre。
- 融合算法:`slerp`(默认,保范数)、`lerp`(调试)、`attention`(结构感知)。

## 4. 关键设计决策

| 决策 | 选择 | 理由 |
|---|---|---|
| 声学主干 | 条件流匹配 DiT(非自回归) | 一次前向出全部帧,时长可控,无需自回归缓存 |
| 对齐方式 | 显式 `mel2note` 映射 | 把对齐从"模型自己学"变成"前端给定",可控可调试 |
| 音高表示 | 20 音分对数分档 (361 bins) | 覆盖 C1–B6,清音用 0,嵌入查表高效 |
| 音色条件 | 参考 mel 作为不加噪前缀 | 零样本克隆无需额外编码器 |
| 声码器 | Vocos(ConvNeXt 主干 + ISTFT 头) | 与发布权重一致,纯卷积、推理快 |
| 混合方式 | 双轴 seed 权重 + Slerp | 与产品化声线模型一致,权重可解释 |
| 多语言音素 | `lang_symbol` 带语言前缀 | 同一 IPA 符号在不同语言实现不同,必须区分 |

## 4.1 已核实的权重结构

以下数字由 `pretrained_models/SoulX-Singer/model.pt` 的 state_dict 实测得出
(总计 704.5 M 参数,587 个张量),本项目的模型与之逐键对齐,可 `strict=True` 加载。

| 组件 | 结构 |
|---|---|
| 符号编码器 | 4 个 ConvNeXtV2 块,宽度 512,MLP 扩展 ×2 |
| 声学 DiT | 22 层,隐藏 1024,16 头,SwiGLU MLP(4096);注意力与 MLP 均无 bias |
| 归一化 | 无仿射 LayerNorm + 线性投影,存为 `to_weight` |
| 条件/时间入口 | `cond_mlp`、`diff_step_mlp`、`mel_mlp`、`mel_out_mlp` 四条独立 MLP |
| 声码器 | Vocos:ConvNeXt 主干 30 层(1024 宽,GRN 无参数,`gamma` 缩放残差),ISTFT 头输出 1922 维 |
| mel 前端 | 作为 buffer 存于 checkpoint(`mel_basis` 128×961,`hann_window` 1920) |

## 5. 训练策略

- **声库训练**:`VoicebankTrainer` 以 pretrained 权重初始化,对单歌手数据微调。
- **损失**:流匹配速度场 L1(`|v_pred − z|`),屏蔽 padding 与 prompt 区。
- **数据要求**:至少 10 分钟同一歌手的干净演唱,覆盖音区与力度。
- **显存**:小配置 (768 隐藏 / 12 层) 在 16 GB 上可训练;发布配置 (1024/22) 用于推理。

## 6. 扩展点

- 新增语言:在 `phone_set.py` 的 `LANGUAGES` 加一条并补音素表。
- 新增声码器:实现 `Vocoder.set_network` 所需接口即可。
- 新增融合算法:`voices/library.py::blend_vectors` 加一个分支。
- 接入真实声线权重:把 `Seed.checkpoint` 指向训练产出的 checkpoint。
