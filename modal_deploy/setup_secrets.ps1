<#
.SYNOPSIS
    Interactive script to create/update the `research-assist-secrets` Modal Secret safely.
    Never writes real API keys or tokens into git or repository files.
#>
param(
    [string]$SecretName = "research-assist-secrets"
)

$ErrorActionPreference = "Stop"

function New-RandomToken([int]$Bytes = 24) {
    $buf = New-Object byte[] $Bytes
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($buf)
    return ([Convert]::ToBase64String($buf) -replace '\+', '-' -replace '/', '_' -replace '=', '')
}

Write-Host "=== Thiet lap Modal Secret '$SecretName' cho Research-Assist ===" -ForegroundColor Cyan
Write-Host "(Tat ca secret duoc day thang len Modal Cloud, KHONG luu vao git hay file local)" -ForegroundColor DarkGray
Write-Host ""

$geminiKeys = Read-Host "1. Nhap GEMINI_API_KEY (hoac nhieu key cach nhau boi dau phay ',')"
if (-not $geminiKeys.Trim()) {
    Write-Warning "Chua nhap GEMINI_API_KEY - he thong se chi chay fallback Qwen3-32B / BYOK."
}
$keyList = @($geminiKeys.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$primaryGemini = if ($keyList.Count -gt 0) { $keyList[0] } else { "" }
$allGeminiKeys = $keyList -join ","

$remoteUrl = Read-Host "2. Nhap REMOTE_INFERENCE_URL cua GPU SpecialistGateway (bo trong neu chua deploy GPU, co the chay lai sau)"
$remoteUrl = $remoteUrl.Trim().TrimEnd("/")

$remoteEmbedUrl = Read-Host "2b. (Tuy chon) Nhap REMOTE_EMBEDDING_URL cua Container 1 EmbeddingWorker de tranh cold-start Gateway khi chi embed (Enter de bo qua)"
$remoteEmbedUrl = $remoteEmbedUrl.Trim().TrimEnd("/")

$remoteTok = Read-Host "3. Nhap REMOTE_INFERENCE_TOKEN bao ve GPU L4 (Enter de tu dong sinh token ngau nhien an toan)"
if (-not $remoteTok.Trim()) {
    $remoteTok = New-RandomToken 24
    Write-Host "   -> Da tu sinh REMOTE_INFERENCE_TOKEN (luu y: giu bi mat de dung cho smoke_test.py)." -ForegroundColor Green
}

$adminTok = Read-Host "4. Nhap APP_ADMIN_TOKEN khoa cac API quan tri/SSRF (Enter de tu dong sinh)"
if (-not $adminTok.Trim()) {
    $adminTok = New-RandomToken 24
    Write-Host "   -> Da tu sinh APP_ADMIN_TOKEN." -ForegroundColor Green
}

$usePublic = Read-Host "5. Bo man hinh dang nhap (mo link vao dung ngay cho nguoi quen test)? [Y/n] (Mac dinh: Y)"
$publicDemoMode = if ($usePublic.Trim().ToLower() -in @("n", "no")) { "false" } else { "true" }

$authPassword = ""
if ($publicDemoMode -eq "false") {
    $authPassword = Read-Host "   Nhap APP_AUTH_PASSWORD cho man hinh dang nhap"
}

$queryLimit = Read-Host "6. Gioi han cau hoi Gemini mien phi / IP / ngay (Enter = 10)"
if (-not $queryLimit.Trim()) { $queryLimit = "10" }

$uploadLimit = Read-Host "7. Gioi han so file PDF upload / IP / ngay (Enter = 5)"
if (-not $uploadLimit.Trim()) { $uploadLimit = "5" }

$maxUploadMb = Read-Host "8. Dung luong PDF toi da moi file (MB) (Enter = 15)"
if (-not $maxUploadMb.Trim()) { $maxUploadMb = "15" }

$scoutLimit = Read-Host "9. Gioi han luot Auto-Scout / IP / ngay (Enter = 5)"
if (-not $scoutLimit.Trim()) { $scoutLimit = "5" }

$reranker4Bit = Read-Host "10. Chay Qwen3-Reranker-4B o BF16 goc (nhanh x2, 100% do chinh xac vi Qwen3-32B da tach container rieng)? [Y/n] (Mac dinh: Y)"
$rerankerFlag = if ($reranker4Bit.Trim().ToLower() -in @("n", "no")) { "true" } else { "false" }

$defaultGeminiModel = Read-Host "11. Model Gemini chinh cho Summarizer/Writer/Vision (Enter = gemini-2.5-flash)"
if (-not $defaultGeminiModel.Trim()) { $defaultGeminiModel = "gemini-2.5-flash" }

$pairs = @(
    "GEMINI_API_KEY=$primaryGemini",
    "GEMINI_API_KEYS=$allGeminiKeys",
    "DEFAULT_LLM_MODEL=$($defaultGeminiModel.Trim())",
    "FALLBACK_LLM_MODEL=gemini-2.5-flash-lite",
    "REMOTE_INFERENCE_URL=$remoteUrl",
    "REMOTE_EMBEDDING_URL=$remoteEmbedUrl",
    "REMOTE_INFERENCE_TOKEN=$($remoteTok.Trim())",
    "APP_PUBLIC_DEMO_MODE=$publicDemoMode",
    "APP_AUTH_PASSWORD=$($authPassword.Trim())",
    "APP_ADMIN_TOKEN=$($adminTok.Trim())",
    "FREE_DAILY_QUERY_LIMIT=$($queryLimit.Trim())",
    "FREE_DAILY_UPLOAD_LIMIT=$($uploadLimit.Trim())",
    "FREE_MAX_UPLOAD_MB=$($maxUploadMb.Trim())",
    "FREE_DAILY_SCOUT_LIMIT=$($scoutLimit.Trim())",
    "MODAL_RERANKER_4BIT=$rerankerFlag",
    "MODAL_SCALEDOWN_SECONDS=180",
    "EXECUTION_MODE=hybrid",
    "HYBRID_PROVIDER_PROFILE=gemini_first",
    "PLANNER_LLM_HIGH_COMPLEXITY_ONLY=true",
    "MODAL_REMOTE_LAYOUT_ENABLED=false",
    "FIGURE_VISION_PROVIDER=auto",
    "FIGURE_OCR_LANGUAGE=eng+vie",
    "EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B",
    "MODAL_EMBEDDING_MAX_TOKENS=2048"
)

Write-Host ""
Write-Host "Dang cap nhat Modal Secret '$SecretName'..." -ForegroundColor Cyan
& python -m modal secret create $SecretName @pairs --force

Write-Host ""
Write-Host "Hoan tat cap nhat Modal Secret '$SecretName'!" -ForegroundColor Green
Write-Host "Goi y tiep theo:" -ForegroundColor Yellow
Write-Host "  1) Deploy GPU Server: python -m modal deploy modal_deploy/modal_server.py"
Write-Host "  2) Neu luc nay ban bo trong REMOTE_INFERENCE_URL, hay chay lai script nay de dan URL GPU vua nhan."
Write-Host "  3) Deploy Web App:    python -m modal deploy modal_deploy/modal_web.py"
