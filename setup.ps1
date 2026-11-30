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
$assetDir = if ($ModelAssets) { $ModelAssets } else { Join-Path $projectRoot 'data\exports\model-release' }
$archiveNames = @('claimcheck-verifier.zip', 'claimcheck-localizer.zip', 'claimcheck-repair.zip')
$archivesPresent = @($archiveNames | Where-Object { -not (Test-Path -LiteralPath (Join-Path $assetDir $_)) }).Count -eq 0
$tasks = @('verifier', 'localizer', 'repair')
$customWeightsPresent = @($tasks | Where-Object {
    -not (Test-Path -LiteralPath (Join-Path $projectRoot "data\models\custom\$_\model.safetensors"))
}).Count -eq 0
if ($archivesPresent -or $customWeightsPresent) {
    Invoke-Checked $python @('scripts/restore_custom_models.py', '--offline', '--asset-dir', $assetDir)
} elseif ($ModelAssets) {
    throw "ModelAssets folder must contain all three claimcheck-*.zip files: $assetDir"
} else {
    Write-Warning 'Custom model archives are not in this code-only clone yet. The dashboard and indexing will run; custom questions need the model archives later.'
}

Invoke-Checked $python @('scripts/download_embedding_model.py')
Invoke-Checked $python @('scripts/download_quantized_generator.py')
Invoke-Checked $python @('scripts/start_local_app.py')
Write-Host 'Open http://127.0.0.1:8000/ in your browser.'
