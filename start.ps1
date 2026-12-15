# AI_singer 一键启动菜单
# 用法：在项目根目录右键 -> 使用 PowerShell 运行，或执行 .\start.ps1
# 也可直接传参跳过菜单：.\start.ps1 serve / .\start.ps1 info

param(
  [Parameter(Position = 0)]
  [string]$Action = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $Root ".env\python.exe"
$Port = 8765

function Write-Head($text) {
  Write-Host ""
  Write-Host ("=" * 58) -ForegroundColor DarkGray
  Write-Host "  $text" -ForegroundColor Cyan
  Write-Host ("=" * 58) -ForegroundColor DarkGray
}

function Invoke-Cli {
  param([string[]]$CliArgs)
  # 必须在项目根目录运行，-m 才能找到 ai_singer 包
  # Out-Host：输出直接上屏，不会被调用方的赋值捕获
  Push-Location $Root
  try {
    & $Py -m ai_singer.cli @CliArgs | Out-Host
  } finally {
    Pop-Location
  }
}

function Test-Env {
  if (-not (Test-Path $Py)) {
    Write-Host "找不到 Python 环境：$Py" -ForegroundColor Red
    Write-Host "请先按 docs/SETUP.md 创建 .env 虚拟环境。" -ForegroundColor Yellow
    exit 1
  }
}

function Start-Server {
  $busy = $false
  try {
    $null = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/api/health" -UseBasicParsing -TimeoutSec 2
    $busy = $true
  } catch { $busy = $false }

  if ($busy) {
    Write-Host "服务已在运行：http://127.0.0.1:$Port" -ForegroundColor Yellow
  } else {
    Write-Host "正在启动 Web 服务..." -ForegroundColor Green
    # 不用 -RedirectStandard*：重定向会让子进程继承调用者的管道句柄，
    # 外层管道在服务运行期间一直不关闭，终端看起来就像卡住。
    # 不重定向时 Start-Process 立即返回，服务独立运行（日志见 serve 控制台）。
    Push-Location $Root
    try {
      $proc = Start-Process -FilePath $Py `
        -ArgumentList "-m", "ai_singer.cli", "serve", "--port", "$Port" `
        -PassThru -WindowStyle Hidden
    } finally {
      Pop-Location
    }
    $ready = $false
    for ($i = 0; $i -lt 40; $i++) {
      Start-Sleep -Milliseconds 750
      try {
        $null = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/api/health" -UseBasicParsing -TimeoutSec 2
        $ready = $true
        break
      } catch { }
    }
    if ($ready) {
      Write-Host "已启动（PID $($proc.Id)）：http://127.0.0.1:$Port" -ForegroundColor Green
    } else {
      Write-Host "启动超时，请检查 .env 环境与端口占用。" -ForegroundColor Red
      return
    }
  }
  # explorer.exe 已在运行：由它打开链接，浏览器不会成为本脚本的子进程
  # （否则脚本会一直等浏览器关闭，终端被挂住）
  Start-Process "explorer.exe" -ArgumentList "http://127.0.0.1:$Port"
  Write-Host "浏览器已打开 http://127.0.0.1:$Port" -ForegroundColor Green
}

function Stop-Server {
  $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like "*ai_singer.cli serve*" }
  if (-not $procs) {
    Write-Host "没有正在运行的服务。" -ForegroundColor Yellow
    return
  }
  foreach ($p in $procs) {
    Stop-Process -Id $p.ProcessId -Force
    Write-Host "已停止 PID $($p.ProcessId)" -ForegroundColor Green
  }
}

function Show-Info { Invoke-Cli @("info") }

function Show-Voices {
  Push-Location $Root
  try {
    & $Py -c @"
from ai_singer.voices import VoiceLibrary
vs = VoiceLibrary().list()
if not vs:
    print('声库为空。')
for v in vs:
    kind = '混合' if v.is_blend else {'cloned': '克隆', 'built': '自制', 'collected': '社区'}.get(v.kind, v.kind)
    print(f'{kind:4s}  {v.name}')
"@ | Out-Host
  } finally { Pop-Location }
}

function Do-Clone {
  $name = Read-Host "声线名称"
  $audio = Read-Host "参考音频路径（3-10 秒干净人声）"
  if (-not $name -or -not $audio) { Write-Host "已取消。" -ForegroundColor Yellow; return }
  Invoke-Cli @("clone", "--name", $name, "--audio", $audio)
}

function Do-Blend {
  $base = Read-Host "基底声线名称"
  $name = Read-Host "新混合声线名称"
  if (-not $base -or -not $name) { Write-Host "已取消。" -ForegroundColor Yellow; return }
  Invoke-Cli @("blend", "create", "--name", $name, "--base", $base)
  $seed = Read-Host "要加入的 seed 声线（留空跳过）"
  if ($seed) {
    $timbre = Read-Host "Timbre 权重 0-1（回车默认 0.2）"
    $style = Read-Host "Style 权重 0-1（回车默认 0.2）"
    $add = @("blend", "add", "--name", $name, "--seed", $seed)
    if ($timbre) { $add += @("--timbre", $timbre) }
    if ($style) { $add += @("--style", $style) }
    Invoke-Cli $add
  }
}

function Do-Convert {
  $source = Read-Host "源人声文件路径（纯人声轨）"
  if (-not $source) { Write-Host "已取消。" -ForegroundColor Yellow; return }
  Show-Voices
  $ref = Read-Host "参考：声库声线名称，或参考音频路径"
  if (-not $ref) { Write-Host "已取消。" -ForegroundColor Yellow; return }
  $out = Read-Host "输出文件（回车默认 song_data\outputs\replaced.wav）"
  if (-not $out) { $out = "song_data\outputs\replaced.wav" }
  Push-Location $Root
  try {
    Invoke-Cli @("convert", "--source", $source, "--reference", $ref, "--out", $out)
  } finally { Pop-Location }
}

function Do-Synth {
  $score = Read-Host "乐谱 JSON 路径"
  if (-not $score) { Write-Host "已取消。" -ForegroundColor Yellow; return }
  Show-Voices
  $voice = Read-Host "声线名称"
  $out = Read-Host "输出文件（回车默认 song_data\outputs\synth.wav）"
  if (-not $out) { $out = "song_data\outputs\synth.wav" }
  Invoke-Cli @("synth", "--voice", $voice, "--score", $score, "--out", $out)
}

function Show-Menu {
  Write-Head "AI_singer - AI 声库工作室"
  Write-Host ""
  Write-Host "  1) 启动 Web 服务并打开浏览器" -ForegroundColor White
  Write-Host "  2) 查看环境信息 (info)"
  Write-Host "  3) 查看声库声线"
  Write-Host "  4) 克隆声线"
  Write-Host "  5) 混合声线"
  Write-Host "  6) 人声替换 (SVC)"
  Write-Host "  7) 演唱合成"
  Write-Host "  8) 停止 Web 服务"
  Write-Host "  0) 退出"
  Write-Host ""
}

function Invoke-Choice([string]$choice) {
  switch ($choice) {
    "1" { Start-Server }
    "2" { Show-Info }
    "3" { Show-Voices }
    "4" { Do-Clone }
    "5" { Do-Blend }
    "6" { Do-Convert }
    "7" { Do-Synth }
    "8" { Stop-Server }
    "0" { return $false }
    default { Write-Host "无效选项。" -ForegroundColor Yellow }
  }
  return $true
}

Test-Env

# 命令行传参时不显示菜单
if ($Action) {
  $map = @{ serve = "1"; info = "2"; voices = "3"; clone = "4"; blend = "5"; convert = "6"; synth = "7"; stop = "8" }
  if (-not $map.ContainsKey($Action)) {
    Write-Host "用法：.\start.ps1 [serve|info|voices|clone|blend|convert|synth|stop]" -ForegroundColor Yellow
    exit 1
  }
  $null = Invoke-Choice $map[$Action]
  exit 0
}

while ($true) {
  Show-Menu
  $choice = Read-Host "请选择"
  if (-not (Invoke-Choice $choice)) { break }
  Write-Host ""
  $null = Read-Host "按回车返回菜单"
}
