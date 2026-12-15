# ACE Studio 黑盒分析报告

> 分析对象:`C:\Program Files\ACE Studio`(闭源商业桌面软件,Qt6/QML 前端 + 独立 ML worker)。
> 方法:公开文档 + 本地安装目录的静态文件观察 + 软件自带 CLI 的公开查询命令。
> **未进行反编译,未提取任何权重或代码。** 所有结论均为"可观察行为 + 文件元数据"的推断。

## 1. 进程与运行时布局

| 组件 | 文件 | 观察 |
|---|---|---|
| 前端 | `ACE Studio.exe` | Qt6 / QML 界面 |
| 推理 worker | `MLServiceProvider.exe` | 与界面解耦的后台进程 |
| 推理运行时 | ONNX Runtime | 后端包含 DirectML 与 OpenVINO(适配不同硬件) |
| 模型目录 | `mlaudio\` | 多个 `.onnx` 模型,普遍为 fp16 |

设计启示:UI 与推理分离,模型以 ONNX 形式热插拔,后端随硬件选择执行提供器。本项目采用 FastAPI 后端 + 浏览器前端,同样把界面与推理解耦。

## 2. 模型清单(静态观察)

### 2.1 声码器 `mlaudio\refinegan2_sota_grouped_fp16.onnx` (~204 MB)

```
输入: mel          [1, 128, 960]
      pulse_folded [1, 16, 15360]
      noise        [1, 16, 15360]
输出: audio_folded [1, 16, 15360]
```

推断:
- 帧率 50 Hz(960 帧 = 19.2 秒),上采样 16 倍 → 15360 采样点,即 **800 Hz 的折叠表示**。
- `pulse_folded` 是**音高脉冲模板**,即用 F0 生成的激励信号。歌声声码器引入显式脉冲,能让高音区的周期性与谐波结构更稳定。
- `noise` 为随机相位/噪声输入,用于气声与谐波间细节。
- 输出为 16 通道折叠波形,最后需 unfold 成单声道。

启示:本项目在 `content_encoder.build_pitch_template` 中实现了同样的"音高脉冲模板"生成,并在 `vocoder.py` 中保留了接收 pulse / noise 的可插拔接口。

### 2.2 隐式解码器 `mlaudio\dcae_decoder_v4lite_1024_fp16.onnx` (~62 MB)

```
输入: codes [1, 6, 64, 8]  (float16)
输出: pred_mel, pred_f0
```

推断:
- 4 级 RVQ(残差向量量化),码本 64,000 条目,每级 6 维 → 潜空间高度压缩。
- 一次解码同时输出 mel 与 F0,即**声学与音高联合解码**。
- 名称中的 `1024` 可能指码本或潜维规模,`v4lite` 为第四代轻量版。

配套文件:`codebooks.npy`(码本)、`scales.npy`(各 stage 缩放)、`zero_codes.npy`(空码,用于填充)。

启示:把音高作为解码器的显式输出(而不是只在后处理里回归)能提升音准。本项目在 `SoulXSingerModel` 的输出中保留 mel,并由显式 F0 条件控制音高。

### 2.3 时长模型 `mlaudio\mel2dur.onnx` (~29 MB)

```
输入: mel       [1, 94, T]
      uniform_phn [1, T]
输出: logits    [1, T, 1653]
```

推断:
- `1653 = 551 × 3`,即 **551 个音素 × 3 个 HMM 式状态**(起始 / 中间 / 结束)。
- 这是音素级时长预测器:给定 mel 与均匀分布的音素序列,输出每个音素在每个状态上的停留概率。
- `94` 可能是 mel 的子带数或聚合维。

### 2.4 音素表 `mel2dur_phoneme_vocab.json`

488 个活跃音素,带语言前缀:

| 前缀 | 语言 |
|---|---|
| `zh_` | 中文 |
| `ja_` | 日语 |
| `en_` | 英语 |
| `es_` | 西班牙语 |
| `ko_` | 韩语 |
| `fr_` | 法语 |
| `it_` | 意大利语 |
| `pt_` | 葡萄牙语 |

外加 9 个辅助符号:`sil`、`pau`、`br`(换气)、`sp`、`pad_*`(填充)。

启示:音素以"语言前缀 + 符号"标识,避免同一 IPA 符号在不同语言间冲突。本项目 `phone_set.py` 采用完全相同的组织方式,并同样预留 8 种语言。

## 3. 音节语法

ACE Studio 的音素串遵循严格的 `head* vowel+ tail*` 结构:

- `head`:声母 / 前置辅音(可 0 到多个,如复辅音)
- `vowel`:韵母 / 元音(至少 1 个,可多个构成复韵母)
- `tail`:韵尾 / 后置辅音(可 0 到多个)

本项目 `phone_set.py::parse_syllable` 直接实现了这条语法校验,用于在 G2P 后捕获非法音节。

## 4. 声线与 Seed 配方机制

通过软件自带的 CLI 查询(公开的只读命令)可观察到:

- 每个声线在内部都是一份 **seed 配方**:普通声线为 1 个 seed,混合声线为多个。
- 每个 seed 携带 **两条独立权重**:`Timbre`(音色)与 `Style`(唱法/风格),取值范围 0.0–1.0。
- 新增 seed 的默认权重为 **0.2**,即新加入的是"修饰"而非"等分"。
- 部分 seed 支持 `link`,让 Style 跟随 Timbre。

启示:权重不是简单平均,而是带默认偏置的叠加。本项目 `Seed` 数据类默认值同为 0.2,并在融合时使用 Slerp(球面插值),避免多 seed 平均导致音色被"冲淡"到范数趋零。

## 5. 与本项目的差异

| 方面 | ACE Studio | AI_singer |
|---|---|---|
| 形态 | 闭源商业桌面应用 | 开源本地 Web 应用 |
| 推理格式 | ONNX(fp16),DirectML/OpenVINO | PyTorch(+ ONNX 可插拔声码器) |
| 声学主干 | 未知(潜空间 + 联合解码) | 条件流匹配 DiT(SoulX-Singer) |
| 权重 | 私有 | 可自行训练 / 混合 |
| 可扩展性 | 受限 | 全开源,可替换各模块 |

## 6. 参考

- ACE Studio 官方文档:https://acestudio.ai
- 相关学术工作(技巧控制、风格解耦)见 `ATTRIBUTION.md` 中的 TechSinger、TCSinger 等。
