# 一鍵執行：掃描 PDF → 萃取股東/配偶/簽名 → 輸出 Excel
# 用法：.\run.ps1
# 若出現「已停用指令碼執行」：改雙擊 run.bat，或執行：
#   powershell -ExecutionPolicy Bypass -File .\run.ps1

$ErrorActionPreference = "Stop"

# --- 路徑（依本機環境預設，可自行修改）---
$ProjectDir = $PSScriptRoot
$PythonExe  = "C:\Users\internist\AppData\Local\Programs\Python\Python312\python.exe"
$Script     = Join-Path $ProjectDir "extract_pdf.py"
$InputDir   = Join-Path $ProjectDir "input_docs"
$OutputDir  = Join-Path $ProjectDir "output_files"
$PopplerBin = "C:\Users\internist\AppData\Local\Microsoft\WinGet\Packages\oschwartz10612.Poppler_Microsoft.Winget.Source_8wekyb3d8bbwe\poppler-25.07.0\Library\bin"

# --- 內網 LLM（llama.cpp OpenAI 相容 API）---
$env:OPENAI_BASE_URL = "http://172.18.20.17:8000/v1"
$env:OPENAI_API_KEY  = "local"

$LlmBaseUrl = $env:OPENAI_BASE_URL
$LlmApiKey  = $env:OPENAI_API_KEY
# 視覺讀圖：已載入的 Qwen3.6 支援讀圖；GLM-4.7-Flash 僅文字
$LlmModel   = "Qwen3.6-35B-A3B-UD-Q4_K_M-no-reasoning.gguf"

# --- 執行參數 ---
$OutputName = "股東解析結果.xlsx"
$ParseMode  = "vision"      # vision=LLM直接讀圖(快) | hybrid=OCR+規則+LLM
$Dpi        = 200
$MaxPages   = $null
$PageStart  = 1             # 1=全部頁面；僅掃後段可設 4
$UseFast    = $false        # $true → 加 --fast
$ClearCache = $false        # $true → 刪除 ocr_cache 後再跑
$TestVision = $false        # $true → 只測 LLM 能否讀圖

# --- 檢查 ---
if (-not (Test-Path $PythonExe)) {
    Write-Error "找不到 Python：$PythonExe"
}
if (-not (Test-Path $Script)) {
    Write-Error "找不到腳本：$Script"
}
if (-not (Test-Path $InputDir)) {
    New-Item -ItemType Directory -Path $InputDir | Out-Null
    Write-Host "已建立輸入資料夾：$InputDir（請放入 PDF/圖片）"
}
if (-not (Get-ChildItem $InputDir -File -ErrorAction SilentlyContinue)) {
    Write-Warning "input_docs 內沒有檔案，請先放入要解析的 PDF。"
}

Set-Location $ProjectDir

if ($ClearCache) {
    $cacheDir = Join-Path $ProjectDir "ocr_cache"
    if (Test-Path $cacheDir) {
        Remove-Item -Recurse -Force $cacheDir
        Write-Host "已清除 OCR 快取：$cacheDir"
    }
}

$argsList = @(
    $Script,
    "--input_dir", $InputDir,
    "--output_dir", $OutputDir,
    "--output_name", $OutputName,
    "--parse_mode", $ParseMode,
    "--ocr_engine", "easyocr",
    "--llm_base_url", $LlmBaseUrl,
    "--llm_api_key", $LlmApiKey,
    "--llm_model", $LlmModel,
    "--dpi", "$Dpi",
    "--poppler_path", $PopplerBin
)

if ($MaxPages) {
    $argsList += @("--max_pages", "$MaxPages")
}
if ($UseFast) {
    $argsList += "--fast"
}
if ($PageStart -gt 1) {
    $argsList += @("--page_start", "$PageStart")
}
if ($TestVision) {
    $argsList += "--test_vision"
}

Write-Host ""
Write-Host "========================================"
Write-Host " 掃描文件解析"
Write-Host " 輸入：$InputDir"
Write-Host " 輸出：$OutputDir"
Write-Host " LLM ：$LlmModel @ $LlmBaseUrl"
Write-Host "========================================"
Write-Host ""

& $PythonExe @argsList

if ($LASTEXITCODE -ne 0) {
    Write-Error "執行失敗，結束碼：$LASTEXITCODE"
}

Write-Host ""
Write-Host "完成。請到 output_files 查看 Excel 與 ocr_text 資料夾。"
