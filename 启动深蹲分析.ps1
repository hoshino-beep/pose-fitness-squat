param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$VideoPath,
    [int]$Person = -1
)

$ErrorActionPreference = 'Stop'
$Project = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Project '.venv\Scripts\python.exe'
$Script = Join-Path $Project 'run_demo.py'

if (-not (Test-Path -LiteralPath $Python)) {
    Write-Error '尚未创建项目虚拟环境。请先按《运行说明.md》的安装步骤创建 .venv 并安装依赖。'
}
if (-not (Test-Path -LiteralPath $VideoPath -PathType Leaf)) {
    Write-Error "找不到视频文件：$VideoPath"
}

if ($Person -ge 0) {
    & $Python $Script $VideoPath --person $Person
} else {
    & $Python $Script $VideoPath
}
exit $LASTEXITCODE
