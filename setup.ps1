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

if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        throw 'Python launcher not found. Install Python 3.14 from https://www.python.org/downloads/windows/ and rerun setup.ps1.'
    }
    Invoke-Checked 'py' @('-3.14', '-m', 'venv', '.venv')
}

$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
Invoke-Checked $python @('-m', 'pip', 'install', '-r', 'requirements.txt')

$restoreArgs = @('scripts/restore_custom_models.py')
if ($ModelAssets) { $restoreArgs += @('--asset-dir', $ModelAssets, '--offline') }
Invoke-Checked $python $restoreArgs

Invoke-Checked $python @('scripts/download_embedding_model.py')
Invoke-Checked $python @('scripts/download_quantized_generator.py')
Invoke-Checked $python @('scripts/start_local_app.py')
Write-Host 'Open http://127.0.0.1:8000/ in your browser.'
