# AirLLM Nightshift

A local web dashboard for [AirLLM](https://github.com/lyogavin/airllm), which runs models that are far bigger
than your GPU's memory by streaming them from disk **one layer at a time**.

It adds three things on top of AirLLM:

1. **Live status** – which model is loaded, how many layers it streams, which layer is running right now,
   tokens/sec, sec/token, VRAM/RAM/disk, and a console view of the download and split progress.
2. **Chat and files** – chat with the loaded model, attach `txt/md/csv/json/py/pdf/docx` files, and download
   the chat or the last answer.
3. **Planner → worker → review for long runs** – because AirLLM is slow, a fast local model (via
   [Ollama](https://ollama.com)) interviews you and turns a vague request into a complete brief. AirLLM then works on it
   unattended, saving progress every few hundred tokens so you can stop, resume, or survive a crash. When it finishes,
   the planner reviews the output against a checklist.

Everything runs on your own machine. No API keys, and nothing is sent anywhere except to your local Ollama.

## Is it fast?

No, and it isn't meant to be. Every generated token reads the whole model from disk, so expect seconds per token
(more for bigger models). Rough guide on an NVMe drive: a 7B model in 4-bit is on the order of 1–2 s/token, a 70B model
around 10+ s/token. A 9-hour job yields a few thousand tokens. For everyday chat, use LM Studio or Ollama.
This is for experiments where a model too big for your GPU is worth the wait.

## Requirements

- Windows 10/11 (the launchers are `.bat` files; the Python app itself is cross-platform)
- NVIDIA GPU with recent drivers (CPU-only works but is far slower)
- Python 3.10–3.12 with the `py` launcher
- [Ollama](https://ollama.com) with at least one model pulled, for the planner (`ollama pull llama3.1:8b`, for example)
- Free disk space of about **2× the model size**, because AirLLM stores per-layer copies

## Setup

1. Download or clone this repo.
2. Double-click `setup_airllm.bat`. It creates a `venv` here and installs CUDA PyTorch and AirLLM.
   The script uses the `cu124` PyTorch build; edit it if your GPU needs a different one.
3. Double-click `dashboard\install_dashboard.bat` (adds Flask, psutil, pypdf, python-docx).
4. Double-click `dashboard\run_dashboard.bat`. It opens <http://127.0.0.1:7860>.

## Using it

1. In **Model**, enter a Hugging Face id (for example `Qwen/Qwen2.5-7B-Instruct`), choose compression and a context
   length (use 4096 for long jobs), then press **Load model**. The first load downloads and splits the model, which can
   take a long time. **Cancel loading** stops it, and a later load picks up where it left off.
2. On the **Planner chat** tab, describe your project and answer the planner's questions. Paste examples of good output
   if you have them. Press **Finalize brief**, edit the brief if needed, then **Start worker job**.
3. Watch progress in the job panel. **Stop** keeps everything written so far, and **Resume** continues from it.
4. When it's done, use **Review with planner** and download the output and review.

Models must be ones AirLLM supports (Llama, Qwen, Mistral/Mixtral, DeepSeek, Gemma, Phi, ChatGLM, Baichuan, InternLM,
Yi and others; see AirLLM's documentation). Gated models (such as Llama) need a Hugging Face login first.

## Files

| Path | Purpose |
|---|---|
| `setup_airllm.bat` | Creates the venv and installs PyTorch + AirLLM |
| `run_airllm.py`, `run_airllm.bat` | Minimal command-line chat with AirLLM |
| `dashboard/app.py` | Flask backend: model loading, layer tracking, chat, jobs, planner/review |
| `dashboard/index.html` | The dashboard UI |
| `dashboard/jobs/` | Your job briefs, outputs and reviews (git-ignored) |

## Limitations

- Text only. No audio or image input.
- Tested end-to-end with small test models and a mock Ollama server; behaviour with large models depends on your
  hardware and on AirLLM's support for that architecture.
- A small planner model may sometimes return a malformed brief. Press Finalize again or use a larger planner.
- During a long job, once the output outgrows the context window, only the most recent part of the output is visible to
  the model, so keep targets modest.
- Runs a local web server on `127.0.0.1` only. Don't expose it to a network: there is no authentication.

## Credits and license

Built on [AirLLM](https://github.com/lyogavin/airllm) and [Ollama](https://ollama.com); this project is independent
of both. Released under the MIT License (see `LICENSE`).
