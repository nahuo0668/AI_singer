# 环境搭建 · AI_singer

## 1. Python 环境

项目环境位于 `F:\code-chs\AI_singer\.env`(Conda 环境,Python 3.12)。

```powershell
# 如环境不存在,用清华镜像重建
conda create -p F:\code-chs\AI_singer\.env python=3.12 -y `
  --override-channels `
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main `
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free
```

## 2. PyTorch (CUDA 12.4)

官方源在国内非常慢。实测可用的路径是上海交大镜像(约 46 MB/s):

```powershell
$env:PY = 'F:\code-chs\AI_singer\.env\python.exe'
$base = 'https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/'
& curl.exe -L -C - -o torch-2.6.0+cu124-cp312-cp312-win_amd64.whl "$base`torch-2.6.0%2Bcu124-cp312-cp312-win_amd64.whl"
& curl.exe -L -C - -o torchaudio-2.6.0+cu124-cp312-cp312-win_amd64.whl "$base`torchaudio-2.6.0%2Bcu124-cp312-cp312-win_amd64.whl"

& $env:PY -m pip install --find-links . -i https://pypi.tuna.tsinghua.edu.cn/simple `
  'torch==2.6.0+cu124' 'torchaudio==2.6.0+cu124'
```

验证:

```powershell
& $env:PY -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 2.6.0+cu124 True NVIDIA RTX 5000 Ada Generation Laptop GPU
```

## 3. 其余依赖

```powershell
& $env:PY -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple `
  numpy scipy soundfile librosa pydantic fastapi uvicorn python-multipart `
  PyYAML pypinyin g2p-en mido tqdm rich pytest httpx

# g2p-en 需要 NLTK 数据
& $env:PY -c "import nltk; nltk.download(['averaged_perceptron_tagger','averaged_perceptron_tagger_eng','cmudict'])"
```

## 4. 预训练权重

放到 `pretrained_models\SoulX-Singer\`:

| 文件 | 用途 |
|---|---|
| `model.pt` | SVS 主模型(约 2.7 GB) |
| `model-svc.pt` | 歌声转换变体 |
| `config.yaml` | 结构配置(与权重一同读取) |

## 5. 运行

```powershell
# 本地 Web 应用
& $env:PY -m ai_singer.cli serve
# 浏览器打开 http://127.0.0.1:8765

# 命令行
& $env:PY -m ai_singer.cli info
& $env:PY -m ai_singer.cli phonemes --lyric "你好 world"

# 测试
& $env:PY -m pytest tests -q
```

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| `torch` 下载极慢或卡住 | 改从 `mirror.sjtu.edu.cn/pytorch-wheels/cu124/` 下载 |
| `No module named 'numpy'` | torch 先于 numpy 安装,补装 numpy 即可 |
| `nltk` 拒绝代理下载 | 设置 `$env:NLTK_ALLOW_PROXIED_URLOPEN='1'` |
| `FileNotFoundError: checkpoint not found` | 确认 `pretrained_models\SoulX-Singer\model.pt` 存在 |
| CUDA out of memory | 缩短乐谱,或降低 `n_steps` |
