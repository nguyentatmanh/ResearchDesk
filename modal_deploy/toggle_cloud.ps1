<#
.SYNOPSIS
    One-command start / stop / status manager for Research-Assist Modal Cloud apps.
.EXAMPLE
    .\modal_deploy\toggle_cloud.ps1 stop
    .\modal_deploy\toggle_cloud.ps1 start
    .\modal_deploy\toggle_cloud.ps1 status
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("start", "stop", "status")]
    [string]$Action = "status",
    [string]$GpuAppName = "research-assist",
    [string]$WebAppName = "research-assist-web"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

switch ($Action) {
    "stop" {
        Write-Host "Dang tat han WebApp ('$WebAppName') va GPU Server ('$GpuAppName') tren Modal..." -ForegroundColor Yellow
        try { python -m modal app stop $WebAppName } catch { Write-Warning "WebApp stop note: $_" }
        try { python -m modal app stop $GpuAppName } catch { Write-Warning "GPU app stop note: $_" }
        Write-Host "Da tat han ca 2 app! Link web khong con truy cap duoc cho den khi ban chay 'start' lai." -ForegroundColor Green
    }
    "start" {
        Push-Location $RepoRoot
        try {
            Write-Host "[1/2] Dang deploy lai GPU Server (modal_deploy/modal_server.py)..." -ForegroundColor Cyan
            python -m modal deploy modal_deploy/modal_server.py
            Write-Host "[2/2] Dang deploy lai WebApp (modal_deploy/modal_web.py)..." -ForegroundColor Cyan
            python -m modal deploy modal_deploy/modal_web.py
            Write-Host "Da bat lai thanh cong! Ca 3 container van giu min_containers=0 (ngu `$0 khi ranh)." -ForegroundColor Green
        } finally {
            Pop-Location
        }
    }
    "status" {
        Write-Host "Danh sach Modal apps hien tai:" -ForegroundColor Cyan
        python -m modal app list
    }
}
