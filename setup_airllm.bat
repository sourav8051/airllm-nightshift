@echo off
setlocal
title AirLLM setup
set "ROOT=%~dp0"
echo === AirLLM setup ===
echo Install folder: %ROOT%

where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher "py" not found. Install Python 3.10-3.12 from python.org, tick "Add to PATH", then re-run.
  pause & exit /b 1
)

where nvidia-smi >nul 2>nul && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if not exist "%ROOT%" mkdir "%ROOT%"
cd /d "%ROOT%"

rem Prefer 3.12 / 3.11 / 3.10 (best torch+airllm compatibility), else default
set "PYV="
for %%v in (3.12 3.11 3.10) do (
  if not defined PYV ( py -%%v -c "import sys" >nul 2>nul && set "PYV=%%v" )
)
if defined PYV ( py -%PYV% -m venv venv ) else ( py -m venv venv )
if errorlevel 1 ( echo venv creation failed & pause & exit /b 1 )

call venv\Scripts\activate.bat
python -m pip install --upgrade pip
echo Installing CUDA PyTorch...
pip install torch --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 ( echo torch install failed & pause & exit /b 1 )
pip install airllm huggingface_hub
if errorlevel 1 ( echo airllm install failed & pause & exit /b 1 )
rem Optional 4/8-bit block compression for faster layer loading
pip install bitsandbytes

> run_airllm.py (
echo import sys, os, torch
echo from airllm import AutoModel
echo print("CUDA available:", torch.cuda.is_available^(^))
echo model_id = input^("Hugging Face model id or local path (e.g. meta-llama/Llama-3.1-8B-Instruct): "^).strip^(^)
echo comp = input^("Compression [4bit / 8bit / none] (default none): "^).strip^(^) or "none"
echo kw = {} if comp == "none" else {"compression": comp.replace^("bit","bit"^)}
echo model = AutoModel.from_pretrained^(model_id, **kw^)
echo print^("Model loaded. Type 'exit' to quit."^)
echo while True:
echo     p = input^("\nYou: "^)
echo     if p.strip^(^).lower^(^) in ^("exit","quit"^): break
echo     t = model.tokenizer^([p], return_tensors="pt", truncation=True, max_length=512^)
echo     out = model.generate^(t["input_ids"].cuda^(^), max_new_tokens=128, use_cache=True, return_dict_in_generate=True^)
echo     print^("AI:", model.tokenizer.decode^(out.sequences[0], skip_special_tokens=True^)^)
)

> run_airllm.bat (
echo @echo off
echo cd /d "%%~dp0"
echo call venv\Scripts\activate.bat
echo python run_airllm.py
echo pause
)

echo.
echo Verifying install...
python -c "import torch, airllm; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available()); print('airllm OK')"
echo.
echo Done. Launch with: %ROOT%\run_airllm.bat  (you pick the model there)
pause
