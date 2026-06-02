@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHON=C:\Users\internist\AppData\Local\Programs\Python\Python312\python.exe"
set "POPPLER=C:\Users\internist\AppData\Local\Microsoft\WinGet\Packages\oschwartz10612.Poppler_Microsoft.Winget.Source_8wekyb3d8bbwe\poppler-25.07.0\Library\bin"

echo ========================================
echo Scan BR Form Parser
echo ========================================
echo.

"%PYTHON%" "%~dp0extract_pdf.py" ^
  --input_dir "%~dp0input_docs" ^
  --output_dir "%~dp0output_files" ^
  --output_name "results.xlsx" ^
  --parse_mode vision ^
  --no_vision_fallback ^
  --llm_base_url "http://172.18.20.17:8000/" ^
  --llm_api_key local ^
  --llm_model "Qwen3.6-35B-A3B-UD-Q4_K_M-no-reasoning.gguf" ^
  --dpi 250 ^
  --vision_max_width 1800 ^
  --vision_max_tokens 6144 ^
  --vision_parallel 2 ^
  --llm_timeout 600 ^
  --poppler_path "%POPPLER%"

if errorlevel 1 (
  echo.
  echo [FAILED] exit code %errorlevel%
  pause
  exit /b %errorlevel%
)

echo.
echo Done. Check output_files and output_files\ocr_text
pause
