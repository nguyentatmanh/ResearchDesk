param(
    [string]$ZipPath = "",
    [string]$VolumeName = "multi-agent-rag-weights"
)

$ErrorActionPreference = "Stop"

if (-not $ZipPath) {
    $candidates = @(
        "D:\My Project\Multi-Agents\Multi-Agent_RAG\fine tune\research_specialist_weights.zip",
        (Join-Path $PSScriptRoot "research_specialist_weights.zip")
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) {
            $ZipPath = $c
            break
        }
    }
}

if (-not $ZipPath -or -not (Test-Path $ZipPath)) {
    Write-Error "Khong tim thay research_specialist_weights.zip. Hay truyen tham so: .\modal_deploy\upload_weights.ps1 -ZipPath 'duong\dan\toi\research_specialist_weights.zip'"
    exit 1
}

$tmpDir = Join-Path $env:TEMP "research_assist_modal_weights"
if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
New-Item -ItemType Directory -Path $tmpDir | Out-Null

Write-Host "[1/3] Dang giai nen weights tu: $ZipPath" -ForegroundColor Cyan
Expand-Archive -Path $ZipPath -DestinationPath $tmpDir -Force

$fwDir = Join-Path $tmpDir "final_weights"
if (-not (Test-Path $fwDir)) {
    Write-Error "Khong thay thu muc final_weights ben trong file ZIP."
    exit 1
}

Write-Host "[2/3] Dam bao Modal Volume '$VolumeName' da ton tai..." -ForegroundColor Cyan
python -m modal volume create $VolumeName 2>$null | Out-Null

Write-Host "[3/3] Dang day 07_reranker_qwen3 (45 MB) va 04_agent4_fact_checker (2.14 GB) len Modal Volume..." -ForegroundColor Cyan
python -m modal volume put $VolumeName $fwDir /final_weights --force

Write-Host ""
Write-Host "Hoan tat! Kiem tra danh sach file tren Modal Volume:" -ForegroundColor Green
python -m modal volume ls $VolumeName /final_weights
Remove-Item -Recurse -Force $tmpDir
