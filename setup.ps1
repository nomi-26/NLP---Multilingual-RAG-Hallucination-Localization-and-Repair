param(
    [string]$ModelAssets = ''
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE" }
}

$tasks = @('verifier', 'localizer', 'repair')
$customWeightsPresent = @($tasks | Where-Object {
    $weight = Join-Path $projectRoot "data\models\custom\$_\model.safetensors"
    -not (Test-Path -LiteralPath $weight) -or (Get-Item -LiteralPath $weight).Length -lt 100000000
}).Count -eq 0
if (-not $ModelAssets -and -not $customWeightsPresent -and (Test-Path -LiteralPath '.git')) {
    & git lfs version | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw 'Git LFS is required for the custom checkpoints. Install it from https://git-lfs.com/ and rerun setup.ps1.'
    }
    Invoke-Checked 'git' @('lfs', 'install', '--local')
    Invoke-Checked 'git' @('lfs', 'pull', '--include=data/exports/model-release/parts/*.part', '--exclude=')
}

if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        throw 'Python launcher not found. Install Python 3.14 from https://www.python.org/downloads/windows/ and rerun setup.ps1.'
    }
    Invoke-Checked 'py' @('-3.14', '-m', 'venv', '.venv')
}

$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
Invoke-Checked $python @('-m', 'pip', 'install', '-r', 'requirements.txt')
$assetDir = if ($ModelAssets) { $ModelAssets } else { Join-Path $projectRoot 'data\exports\model-release' }
Invoke-Checked $python @('scripts/restore_custom_models.py', '--offline', '--asset-dir', $assetDir)

Invoke-Checked $python @('scripts/download_embedding_model.py')
Invoke-Checked $python @('scripts/download_quantized_generator.py')
Invoke-Checked $python @('scripts/start_local_app.py')
Write-Host 'Open http://127.0.0.1:8000/ in your browser.'
