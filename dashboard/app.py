"""AirLLM local dashboard: load a model, watch layer streaming live, chat, upload/download files.

Run:  python app.py   ->  http://127.0.0.1:7860
torch / airllm are imported lazily so the page opens even before a model is loaded.
"""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from collections import deque
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

HERE = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB per upload

# ----------------------------------------------------------------------------------------
# Console capture: AirLLM prints download / splitting progress (tqdm) to the console. Mirror it
# into a buffer so the dashboard can show it.
# ----------------------------------------------------------------------------------------
LOG_LINES = deque(maxlen=300)
_cur = {"text": "", "last_cr": ""}
_log_lock = threading.Lock()


class Tee:
    def __init__(self, stream):
        self.stream = stream

    def write(self, data):
        try:
            self.stream.write(data)
        except Exception:
            pass
        with _log_lock:
            for part in re.split(r"(\r\n|\r|\n)", data):
                if part in ("\n", "\r\n"):
                    LOG_LINES.append(_cur["text"])
                    _cur["text"] = ""
                    _cur["last_cr"] = ""
                elif part == "\r":
                    if _cur["text"]:
                        _cur["last_cr"] = _cur["text"]
                    _cur["text"] = ""
                else:
                    _cur["text"] += part
        return len(data)

    def flush(self):
        try:
            self.stream.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


sys.stdout = Tee(sys.stdout)
sys.stderr = Tee(sys.stderr)


def log_tail(n=40):
    with _log_lock:
        lines = list(LOG_LINES)[-n:]
        live = _cur["text"] or _cur["last_cr"]
    if live:
        lines.append(live)
    return lines


def say(msg):
    print(f"[dashboard] {msg}")


# ----------------------------------------------------------------------------------------
# Shared state
# ----------------------------------------------------------------------------------------
LOCK = threading.Lock()
S = {
    "state": "idle",  # idle | loading | ready | generating | error
    "model_id": "",
    "compression": "none",
    "max_seq_len": 1024,
    "device": "",
    "layer_total": 0,
    "layer_idx": -1,
    "pass_no": 0,
    "pass_started": 0.0,
    "last_pass_sec": 0.0,
    "layer_sec_avg": 0.0,
    "load_started": 0.0,
    "load_seconds": 0.0,
    "gen_started": 0.0,
    "gen_tokens": 0,
    "partial": "",
    "error": "",
    "checkpoint_path": "",
    "truncated": False,
    "file_note": "",
    "phase": "",
    "cancelled_model": "",
    "fresh": False,
}
HISTORY = []  # [{"role": "user"|"assistant", "content": str, "files": [names]}]
UPLOADS = {}  # id -> {"name", "text", "chars"}
MODEL = {"obj": None}
STOP = {"flag": False}


def hf_cache_bytes(model_id):
    """Size of the downloaded files for a repo id (for download progress)."""
    try:
        from huggingface_hub import constants

        d = Path(constants.HF_HUB_CACHE) / ("models--" + model_id.replace("/", "--"))
        if not d.exists():
            return 0
        total = 0
        for p in d.rglob("*"):
            try:
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                pass
        return total
    except Exception:
        return 0


def dir_bytes(path):
    total = 0
    try:
        for p in Path(path).rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                pass
    except Exception:
        pass
    return total


# ----------------------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------------------
def install_layer_tracker(model):
    """Add our own forward-pre-hooks so we can see which layer is running."""
    layers = list(model.layers)
    S["layer_total"] = len(layers)

    def make(i):
        def hook(module, args):
            now = time.time()
            if i == 0:
                S["pass_no"] += 1
                S["pass_started"] = now
            S["layer_idx"] = i
            elapsed = now - (S["pass_started"] or now)
            if i > 0:
                S["layer_sec_avg"] = elapsed / i
            if i == len(layers) - 1:
                S["last_pass_sec"] = elapsed

        return hook

    for i, m in enumerate(layers):
        m.register_forward_pre_hook(make(i))


PREP = {"proc": None, "cancel": False}

PREP_CODE = (
    "import sys\n"
    "from airllm import AutoModel\n"
    "kw = {}\n"
    "if sys.argv[2] in ('4bit', '8bit'):\n"
    "    kw['compression'] = sys.argv[2]\n"
    "AutoModel.from_pretrained(sys.argv[1], **kw)\n"
    "print('PREP_DONE')\n"
)


def kill_tree(proc):
    try:
        import psutil

        parent = psutil.Process(proc.pid)
        for c in parent.children(recursive=True):
            try:
                c.kill()
            except Exception:
                pass
        parent.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def load_worker(model_id, compression, max_seq_len):
    try:
        # Phase 1 runs in a child process so it can be cancelled: it downloads the weights and splits
        # them into per-layer files (AirLLM resumes / skips whatever is already finished on disk).
        with LOCK:
            S["phase"] = "Downloading and splitting the model (can be cancelled)"
        say(f"preparing {model_id} (compression={compression})")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        proc = subprocess.Popen([sys.executable, "-u", "-c", PREP_CODE, model_id, compression],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        PREP["proc"] = proc
        while True:
            chunk = proc.stdout.read1(4096)
            if not chunk:
                break
            sys.stdout.write(chunk.decode("utf-8", "replace"))
        rc = proc.wait()
        PREP["proc"] = None
        if PREP["cancel"]:
            with LOCK:
                S["state"] = "idle"
                S["phase"] = ""
                S["error"] = ""
                S["cancelled_model"] = model_id if S["fresh"] else ""
            say("load cancelled")
            return
        if rc != 0:
            raise RuntimeError(f"Preparing the model failed (exit code {rc}). See the Console panel for the reason.")

        # Phase 2: the layer files exist now, so this only builds the streaming model in this process.
        import torch
        from airllm import AutoModel

        with LOCK:
            S["phase"] = "Loading into memory"
        kw = {"max_seq_len": max_seq_len}
        if compression in ("4bit", "8bit"):
            kw["compression"] = compression
        t0 = time.time()
        model = AutoModel.from_pretrained(model_id, **kw)
        if PREP["cancel"]:
            del model
            with LOCK:
                S["state"] = "idle"
                S["phase"] = ""
            return
        if getattr(model, "tokenizer", None) is not None and model.tokenizer.pad_token is None:
            model.tokenizer.pad_token = model.tokenizer.eos_token
        install_layer_tracker(model)
        with LOCK:
            MODEL["obj"] = model
            S["device"] = str(getattr(model, "running_device", "?"))
            S["checkpoint_path"] = str(getattr(model, "checkpoint_path", ""))
            S["load_seconds"] = time.time() - t0
            S["state"] = "ready"
            S["phase"] = ""
            S["error"] = ""
        say(f"model ready: {S['layer_total']} layers on {S['device']}")
    except Exception as e:
        with LOCK:
            S["state"] = "error"
            S["phase"] = ""
            S["error"] = f"{type(e).__name__}: {e}"
        say("LOAD FAILED\n" + traceback.format_exc())


@app.post("/api/load")
def api_load():
    d = request.get_json(force=True)
    model_id = (d.get("model_id") or "").strip()
    if not model_id:
        return jsonify(error="Enter a model id or local path."), 400
    with LOCK:
        if S["state"] in ("loading", "generating", "job"):
            return jsonify(error=f"Busy ({S['state']})."), 409
        compression = d.get("compression", "none")
        max_seq_len = int(d.get("max_seq_len") or 1024)
        MODEL["obj"] = None
        PREP["cancel"] = False
        fresh = (not os.path.exists(model_id)) and hf_cache_bytes(model_id) == 0
        S.update(
            state="loading", model_id=model_id, compression=compression, max_seq_len=max_seq_len,
            layer_total=0, layer_idx=-1, pass_no=0, gen_tokens=0, partial="", error="",
            load_started=time.time(), load_seconds=0.0, device="", checkpoint_path="",
            phase="Starting", cancelled_model="", fresh=fresh,
        )
    threading.Thread(target=load_worker, args=(model_id, compression, max_seq_len), daemon=True).start()
    return jsonify(ok=True)


@app.post("/api/load/cancel")
def api_load_cancel():
    if S["state"] != "loading":
        return jsonify(error="Nothing is loading."), 409
    PREP["cancel"] = True
    S["phase"] = "Cancelling…"
    p = PREP["proc"]
    if p is not None:
        kill_tree(p)
    return jsonify(ok=True)


@app.post("/api/load/cleanup")
def api_load_cleanup():
    """Delete the partial download left behind by a cancelled load (only one this attempt started)."""
    mid = S["cancelled_model"]
    if not mid or S["state"] not in ("idle", "error"):
        return jsonify(error="No cancelled download to clean up."), 409
    from huggingface_hub import constants

    root = Path(constants.HF_HUB_CACHE).resolve()
    d = (root / ("models--" + mid.replace("/", "--"))).resolve()
    if os.path.exists(mid) or not d.exists() or root not in d.parents:
        S["cancelled_model"] = ""
        return jsonify(error="Nothing to delete."), 404
    size = dir_bytes(d)
    shutil.rmtree(d, ignore_errors=True)
    S["cancelled_model"] = ""
    say(f"deleted partial download of {mid} ({size/1e9:.2f} GB)")
    return jsonify(ok=True, freed=size)


@app.post("/api/unload")
def api_unload():
    with LOCK:
        if S["state"] in ("loading", "generating", "job"):
            return jsonify(error=f"Busy ({S['state']}). Stop first / wait."), 409
        MODEL["obj"] = None
        S.update(state="idle", layer_total=0, layer_idx=-1, pass_no=0, device="")
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return jsonify(ok=True)


# ----------------------------------------------------------------------------------------
# Uploads
# ----------------------------------------------------------------------------------------
def extract_text(name, raw):
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        r = PdfReader(io.BytesIO(raw))
        return "\n\n".join((p.extract_text() or "") for p in r.pages)
    if ext == ".docx":
        import docx

        d = docx.Document(io.BytesIO(raw))
        return "\n".join(p.text for p in d.paragraphs)
    return raw.decode("utf-8", errors="replace")


@app.post("/api/upload")
def api_upload():
    out = []
    for f in request.files.getlist("files"):
        raw = f.read()
        try:
            text = extract_text(f.filename, raw).strip()
        except Exception as e:
            return jsonify(error=f"Could not read {f.filename}: {e}"), 400
        fid = uuid.uuid4().hex[:8]
        UPLOADS[fid] = {"name": f.filename, "text": text, "chars": len(text)}
        out.append({"id": fid, "name": f.filename, "chars": len(text)})
    return jsonify(files=out)


@app.post("/api/upload/delete")
def api_upload_delete():
    UPLOADS.pop(request.get_json(force=True).get("id"), None)
    return jsonify(ok=True)


# ----------------------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------------------
def build_prompt(tok, messages):
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = ""
    for m in messages:
        text += ("User: " if m["role"] == "user" else "Assistant: ") + m["content"] + "\n"
    return text + "Assistant:"


def gen_worker(user_text, file_ids, max_new, temperature):
    try:
        import torch
        from threading import Thread

        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        model = MODEL["obj"]
        tok = model.tokenizer
        max_seq = S["max_seq_len"]
        budget_tokens = max(64, max_seq - max_new - 64)

        # Attach uploaded files to this turn, limited to what fits in the context window.
        attach = ""
        names = []
        files = [UPLOADS[i] for i in file_ids if i in UPLOADS]
        char_budget = max(200, int(budget_tokens * 3) - len(user_text))
        S["file_note"] = ""
        for f in files:
            names.append(f["name"])
            if char_budget <= 0:
                S["file_note"] = "Some files were dropped: context window full."
                break
            body = f["text"][:char_budget]
            if len(body) < f["chars"]:
                S["file_note"] = f"{f['name']} was cut to {len(body)} of {f['chars']} chars to fit the context ({max_seq} tokens)."
            attach += f"\n\n[Attached file: {f['name']}]\n{body}\n[End of file]"
            char_budget -= len(body)
        content = (user_text + attach) if attach else user_text

        msgs = [{"role": h["role"], "content": h["_model"]} for h in HISTORY] + [{"role": "user", "content": content}]
        HISTORY.append({"role": "user", "content": user_text, "files": names, "_model": content})

        tok.truncation_side = "left"
        prompt = build_prompt(tok, msgs)
        full_len = len(tok(prompt)["input_ids"])
        enc = tok([prompt], return_tensors="pt", truncation=True, max_length=budget_tokens + 64)
        S["truncated"] = full_len > enc["input_ids"].shape[1]
        ids = enc["input_ids"].to(model.running_device)

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return torch.full((input_ids.shape[0],), STOP["flag"], dtype=torch.bool, device=input_ids.device)

        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        gk = dict(
            input_ids=ids, max_new_tokens=max_new, use_cache=True, streamer=streamer,
            stopping_criteria=StoppingCriteriaList([Stop()]), pad_token_id=tok.pad_token_id,
        )
        if temperature and temperature > 0:
            gk.update(do_sample=True, temperature=float(temperature))
        else:
            gk.update(do_sample=False)

        err = {}

        def run():
            try:
                model.generate(**gk)
            except Exception as e:  # surfaced after the stream ends
                err["e"] = f"{type(e).__name__}: {e}"
                err["tb"] = traceback.format_exc()
                streamer.end()

        S.update(gen_started=time.time(), gen_tokens=0, pass_no=0, partial="")
        th = Thread(target=run, daemon=True)
        th.start()
        for piece in streamer:
            S["partial"] += piece
        th.join()
        S["gen_tokens"] = max(S["gen_tokens"], S["pass_no"])
        answer = S["partial"].strip()
        if err:
            say("GENERATION FAILED\n" + err["tb"])
            answer = (answer + "\n\n" if answer else "") + f"[error: {err['e']}]"
        elif STOP["flag"]:
            answer += "\n\n[stopped]"
        HISTORY.append({"role": "assistant", "content": answer, "files": [], "_model": S["partial"].strip()})
        with LOCK:
            S["state"] = "ready"
            S["partial"] = ""
    except Exception as e:
        say("GENERATION SETUP FAILED\n" + traceback.format_exc())
        with LOCK:
            S["state"] = "error" if MODEL["obj"] is None else "ready"
            S["error"] = f"{type(e).__name__}: {e}"
        HISTORY.append({"role": "assistant", "content": f"[error: {e}]", "files": [], "_model": ""})


@app.post("/api/chat")
def api_chat():
    d = request.get_json(force=True)
    msg = (d.get("message") or "").strip()
    if not msg:
        return jsonify(error="Empty message."), 400
    with LOCK:
        if S["state"] != "ready" or MODEL["obj"] is None:
            return jsonify(error=f"Model not ready (state: {S['state']})."), 409
        S["state"] = "generating"
        S["error"] = ""
    STOP["flag"] = False
    threading.Thread(
        target=gen_worker,
        args=(msg, d.get("file_ids") or [], int(d.get("max_new_tokens") or 128), float(d.get("temperature") or 0)),
        daemon=True,
    ).start()
    return jsonify(ok=True)


@app.post("/api/stop")
def api_stop():
    STOP["flag"] = True
    return jsonify(ok=True)


@app.post("/api/clear")
def api_clear():
    with LOCK:
        if S["state"] == "generating":
            return jsonify(error="Busy."), 409
    HISTORY.clear()
    return jsonify(ok=True)


# ----------------------------------------------------------------------------------------
# Status + downloads
# ----------------------------------------------------------------------------------------
def system_stats():
    out = {"gpu_name": "", "vram_used": 0, "vram_total": 0, "ram_used": 0, "ram_total": 0, "disk_free": 0, "torch": ""}
    try:
        import psutil

        vm = psutil.virtual_memory()
        out["ram_used"], out["ram_total"] = vm.used, vm.total
        out["disk_free"] = shutil.disk_usage(str(HERE)).free
    except Exception:
        pass
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        out["torch"] = torch.__version__
        try:
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                out["gpu_name"] = torch.cuda.get_device_name(0)
                out["vram_used"], out["vram_total"] = total - free, total
        except Exception:
            pass
    return out


@app.get("/api/status")
def api_status():
    now = time.time()
    with LOCK:
        s = dict(S)
    gen_elapsed = (now - s["gen_started"]) if s["state"] in ("generating", "job") else 0
    toks = max(s["gen_tokens"], s["pass_no"])
    info = {
        **s,
        "uptime_load": (now - s["load_started"]) if s["state"] == "loading" else s["load_seconds"],
        "gen_elapsed": gen_elapsed,
        "tokens": toks,
        "tok_per_sec": (toks / gen_elapsed) if gen_elapsed > 0 and toks else 0,
        "eta_token_sec": s["last_pass_sec"] or (s["layer_sec_avg"] * s["layer_total"]),
        "sys": system_stats(),
        "log": log_tail(40),
        "plan": plan_public(),
        "job": job_public(),
        "jobs": list_jobs(),
        "history": [{k: v for k, v in h.items() if k != "_model"} for h in HISTORY],
        "uploads": [{"id": k, "name": v["name"], "chars": v["chars"]} for k, v in UPLOADS.items()],
    }
    if s["state"] == "loading" and s["model_id"]:
        info["downloaded_bytes"] = hf_cache_bytes(s["model_id"])
    info["partial_bytes"] = hf_cache_bytes(s["cancelled_model"]) if s["cancelled_model"] and s["state"] != "loading" else 0
    return jsonify(info)


@app.get("/api/download/chat")
def dl_chat():
    lines = [f"# AirLLM chat: {S['model_id']}\n"]
    for h in HISTORY:
        who = "You" if h["role"] == "user" else "Model"
        att = f" (files: {', '.join(h['files'])})" if h.get("files") else ""
        lines.append(f"## {who}{att}\n\n{h['content']}\n")
    return Response("\n".join(lines), mimetype="text/markdown",
                    headers={"Content-Disposition": "attachment; filename=airllm_chat.md"})


@app.get("/api/download/last")
def dl_last():
    ans = next((h["content"] for h in reversed(HISTORY) if h["role"] == "assistant"), "")
    return Response(ans, mimetype="text/plain",
                    headers={"Content-Disposition": "attachment; filename=airllm_answer.txt"})


# ----------------------------------------------------------------------------------------
# Project wrapper: planner (Ollama) -> worker (AirLLM, long unattended run) -> reviewer (Ollama)
# ----------------------------------------------------------------------------------------
JOBS_DIR = HERE / "jobs"
JOBS_DIR.mkdir(exist_ok=True)
PLAN = {"host": os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"), "model": "", "history": [],
        "busy": "", "spec": None, "error": ""}
JOB = {"id": "", "running": False, "stop": False, "live": "", "tail": "", "review_busy": False, "review_error": "", "base": 0.0, "t_session": 0.0}
_NOPROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PLANNER_SYSTEM = (
    "You are the planning assistant for a long-running writing/coding/analysis project. A slower language model "
    "will carry the project out alone for hours and cannot ask questions, so the brief must be complete.\n"
    "Interview the user. Ask at most 3 short, specific questions per message, covering: the goal, the audience, the "
    "format and length, tone and style, must-include and must-avoid items, and ask them to paste 1-3 examples of "
    "good output if they have any. Do NOT write the deliverable yourself. When you have enough, reply starting with "
    "the word READY and summarise the brief in at most 6 bullet points."
)
FINALIZE_PROMPT = (
    "Below is a conversation between a planning assistant and a user. Turn it into a brief for a different, slower "
    "model that will work alone, unattended.\nReply with ONE JSON object with exactly these keys:\n"
    '  "title": short project title (string),\n'
    '  "system_prompt": role, style and hard rules for the worker model (string),\n'
    '  "task_prompt": a complete, self-contained instruction containing every requirement, the output format and '
    "the expected length (string),\n"
    '  "examples": list of {"input": string, "output": string} pairs. Use ONLY examples the user supplied; if none '
    "were supplied you may add up to 2 very short illustrative ones; otherwise an empty list,\n"
    '  "checklist": 5-10 concrete, checkable quality criteria (list of strings),\n'
    '  "target_tokens": integer, approximate length of the final output in tokens (default 1500).\n'
    "Conversation:\n"
)


def ollama(path, payload=None, timeout=1800):
    url = PLAN["host"].rstrip("/") + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if data is not None else "GET")
    try:
        with _NOPROXY.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"Ollama returned {e.code}: {body}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama not reachable at {PLAN['host']} ({e.reason}). Is it running?")


def ollama_chat(messages, fmt=None, keep_alive="2m", num_ctx=8192):
    if not PLAN["model"]:
        raise RuntimeError("Pick a planner model first.")
    p = {"model": PLAN["model"], "messages": messages, "stream": False, "keep_alive": keep_alive,
         "options": {"num_ctx": num_ctx}}
    if fmt:
        p["format"] = fmt
    txt = ollama("/api/chat", p)["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()


def plan_public():
    return {"host": PLAN["host"], "model": PLAN["model"], "history": PLAN["history"], "busy": PLAN["busy"],
            "spec": PLAN["spec"], "error": PLAN["error"]}


@app.get("/api/planner/models")
def api_planner_models():
    try:
        names = [m["name"] for m in ollama("/api/tags", timeout=10).get("models", [])]
        if names and not PLAN["model"]:
            PLAN["model"] = names[0]
        return jsonify(models=names, host=PLAN["host"], model=PLAN["model"])
    except Exception as e:
        return jsonify(models=[], host=PLAN["host"], model=PLAN["model"], error=str(e))


@app.post("/api/planner/config")
def api_planner_config():
    d = request.get_json(force=True)
    if d.get("host"):
        PLAN["host"] = d["host"].strip()
    if "model" in d:
        PLAN["model"] = d["model"].strip()
    return jsonify(ok=True)


def _planner_run(kind, fn):
    def run():
        try:
            fn()
            PLAN["error"] = ""
        except Exception as e:
            PLAN["error"] = str(e)
            say("PLANNER FAILED\n" + traceback.format_exc())
        finally:
            PLAN["busy"] = ""
    PLAN["busy"] = kind
    threading.Thread(target=run, daemon=True).start()


@app.post("/api/planner/chat")
def api_planner_chat():
    msg = (request.get_json(force=True).get("message") or "").strip()
    if not msg:
        return jsonify(error="Empty message."), 400
    if PLAN["busy"]:
        return jsonify(error="Planner is busy."), 409

    def fn():
        PLAN["history"].append({"role": "user", "content": msg})
        try:
            reply = ollama_chat([{"role": "system", "content": PLANNER_SYSTEM}] + PLAN["history"])
        except Exception:
            PLAN["history"].pop()
            raise
        PLAN["history"].append({"role": "assistant", "content": reply})

    _planner_run("chat", fn)
    return jsonify(ok=True)


@app.post("/api/planner/reset")
def api_planner_reset():
    if PLAN["busy"]:
        return jsonify(error="Planner is busy."), 409
    PLAN.update(history=[], spec=None, error="")
    return jsonify(ok=True)


def parse_spec(txt):
    try:
        d = json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, re.S)
        if not m:
            raise RuntimeError("Planner did not return JSON. Try Finalize again or use a larger planner model.")
        d = json.loads(m.group(0))
    ex = []
    for e in d.get("examples") or []:
        if isinstance(e, dict) and e.get("input") and e.get("output"):
            ex.append({"input": str(e["input"]), "output": str(e["output"])})
    chk = [str(c) for c in (d.get("checklist") or []) if str(c).strip()]
    try:
        tt = int(d.get("target_tokens") or 1500)
    except Exception:
        tt = 1500
    spec = {"title": str(d.get("title") or "Untitled project")[:80], "system_prompt": str(d.get("system_prompt") or ""),
            "task_prompt": str(d.get("task_prompt") or ""), "examples": ex, "checklist": chk,
            "target_tokens": max(100, min(tt, 20000))}
    if not spec["task_prompt"].strip():
        raise RuntimeError("Planner returned an empty task prompt. Add detail in the chat and Finalize again.")
    return spec


@app.post("/api/planner/finalize")
def api_planner_finalize():
    if PLAN["busy"]:
        return jsonify(error="Planner is busy."), 409
    if not PLAN["history"]:
        return jsonify(error="Talk to the planner first."), 400

    def fn():
        convo = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in PLAN["history"])
        # keep_alive=0 unloads the planner from the GPU so the worker has the VRAM
        PLAN["spec"] = parse_spec(ollama_chat([{"role": "user", "content": FINALIZE_PROMPT + convo}],
                                              fmt="json", keep_alive=0, num_ctx=8192))

    _planner_run("finalize", fn)
    return jsonify(ok=True)


# ---- jobs ----------------------------------------------------------------------------------
def keep_awake(on):
    """Stop Windows sleeping while a job runs (must be called from the job thread)."""
    if os.name != "nt":
        return
    try:
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x1 if on else 0))
    except Exception:
        pass


def save_job(job):
    p = JOBS_DIR / job["id"] / "job.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def load_job(jid):
    if not re.fullmatch(r"[0-9a-f]{8}", jid or ""):
        return None
    p = JOBS_DIR / jid / "job.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def list_jobs():
    out = []
    for d in sorted(JOBS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)[:30]:
        try:
            j = json.loads((d / "job.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        st = j["status"]
        if st == "running" and not (JOB["running"] and JOB["id"] == j["id"]):
            st = "interrupted"
        out.append({"id": j["id"], "title": j["spec"]["title"], "status": st, "tokens_done": j["tokens_done"],
                    "target_tokens": j["target_tokens"], "has_review": (d / "review.md").exists()})
    return out


def job_public():
    j = load_job(JOB["id"]) if JOB["id"] else None
    if not j:
        return None
    tdone, tgt, el = j["tokens_done"], j["target_tokens"], j.get("elapsed", 0)
    if JOB["running"] and JOB["id"] == j["id"]:
        el = JOB["base"] + time.time() - JOB["t_session"]
    rate = tdone / el if el > 0 and tdone else 0
    return {"id": j["id"], "title": j["spec"]["title"], "status": j["status"], "tokens_done": tdone, "target": tgt,
            "chunks": j.get("chunks", 0), "chunk_tokens": j["chunk_tokens"], "elapsed": el,
            "max_hours": j["max_hours"], "eta": ((tgt - tdone) / rate) if rate else 0, "rate": rate,
            "error": j.get("error", ""), "running": JOB["running"], "tail": (JOB["tail"] + JOB["live"])[-2500:],
            "review_busy": JOB["review_busy"], "review_error": JOB["review_error"],
            "has_review": (JOBS_DIR / j["id"] / "review.md").exists(), "model_id": j.get("model_id", "")}


def spec_messages(spec):
    msgs = []
    if spec["system_prompt"].strip():
        msgs.append({"role": "system", "content": spec["system_prompt"]})
    for e in spec["examples"]:
        msgs += [{"role": "user", "content": e["input"]}, {"role": "assistant", "content": e["output"]}]
    msgs.append({"role": "user", "content": spec["task_prompt"]})
    return msgs


def render_messages(tok, msgs):
    if getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:  # template without a system role: fold it into the first user turn
            if msgs and msgs[0]["role"] == "system":
                rest = [dict(m) for m in msgs[1:]]
                rest[0]["content"] = msgs[0]["content"] + "\n\n" + rest[0]["content"]
                return tok.apply_chat_template(rest, tokenize=False, add_generation_prompt=True)
            raise
    text = ""
    for m in msgs:
        text += {"system": "System: ", "user": "User: ", "assistant": "Assistant: "}[m["role"]] + m["content"] + "\n"
    return text + "Assistant:"


def eos_ids(model, tok):
    ids = set()
    gc = getattr(getattr(model, "model", None), "generation_config", None)
    for src in (getattr(gc, "eos_token_id", None), tok.eos_token_id):
        if isinstance(src, int):
            ids.add(src)
        elif src:
            ids.update(src)
    return ids


def job_worker(job):
    import torch
    from threading import Thread

    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    jd = JOBS_DIR / job["id"]
    out_path = jd / "output.txt"
    JOB.update(id=job["id"], running=True, stop=False, live="", t_session=time.time(), base=job.get("elapsed", 0.0))
    JOB["tail"] = out_path.read_text(encoding="utf-8")[-2500:] if out_path.exists() else ""
    keep_awake(True)
    try:
        model = MODEL["obj"]
        tok = model.tokenizer
        spec, chunk = job["spec"], job["chunk_tokens"]
        header_ids = tok(render_messages(tok, spec_messages(spec)), add_special_tokens=False)["input_ids"]
        eos = eos_ids(model, tok)
        job.update(status="running", error="", model_id=S["model_id"])
        say(f"job {job['id']} started: target {job['target_tokens']} tokens, chunk {chunk}")

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return torch.full((input_ids.shape[0],), JOB["stop"], dtype=torch.bool, device=input_ids.device)

        while True:
            job["elapsed"] = JOB["base"] + time.time() - JOB["t_session"]
            if JOB["stop"]:
                job["status"] = "paused"; break
            if job["elapsed"] > job["max_hours"] * 3600:
                job["status"] = "time_limit"; break
            if job["tokens_done"] >= job["target_tokens"]:
                job["status"] = "done"; break

            partial = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
            avail = S["max_seq_len"] - chunk - 16
            if len(header_ids) > avail * 0.7:
                raise RuntimeError(f"The task prompt (+examples) is {len(header_ids)} tokens, too long for a "
                                   f"{S['max_seq_len']}-token context. Reload the model with a larger context.")
            allowed = avail - len(header_ids)
            p_ids = tok(partial, add_special_tokens=False)["input_ids"] if partial else []
            if len(p_ids) > allowed:  # rolling window: keep the brief, drop the oldest output from view
                p_ids = p_ids[-allowed:]
            tail = p_ids[-8:]
            input_ids = header_ids + p_ids
            n_this = min(chunk, job["target_tokens"] - job["tokens_done"])

            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
            gk = dict(input_ids=torch.tensor([input_ids], device=model.running_device), max_new_tokens=n_this,
                      use_cache=True, streamer=streamer, stopping_criteria=StoppingCriteriaList([Stop()]),
                      pad_token_id=tok.pad_token_id)
            if job["temperature"] > 0:
                gk.update(do_sample=True, temperature=job["temperature"])
            else:
                gk.update(do_sample=False)
            res = {}

            def run():
                try:
                    res["out"] = model.generate(**gk)
                except Exception as e:
                    res["err"] = f"{type(e).__name__}: {e}"
                    res["tb"] = traceback.format_exc()
                    streamer.end()

            S.update(gen_started=time.time(), pass_no=0, gen_tokens=0)
            JOB["live"] = ""
            th = Thread(target=run, daemon=True)
            th.start()
            for piece in streamer:
                JOB["live"] += piece
            th.join()
            if "err" in res:
                say("JOB CHUNK FAILED\n" + res["tb"])
                raise RuntimeError(res["err"])

            new_ids = res["out"][0][len(input_ids):].tolist()
            with_new = tok.decode(tail + new_ids, skip_special_tokens=True)
            before = tok.decode(tail, skip_special_tokens=True) if tail else ""
            text = with_new[len(before):] if with_new.startswith(before) else with_new
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(text)
            job["tokens_done"] += len(new_ids)
            job["chunks"] = job.get("chunks", 0) + 1
            job["elapsed"] = JOB["base"] + time.time() - JOB["t_session"]
            JOB["tail"] = (JOB["tail"] + text)[-2500:]
            JOB["live"] = ""
            save_job(job)
            say(f"job {job['id']}: chunk {job['chunks']} done, {job['tokens_done']}/{job['target_tokens']} tokens")
            if not JOB["stop"] and new_ids and (new_ids[-1] in eos or len(new_ids) < n_this):
                job["status"] = "done"; break
    except Exception as e:
        job["status"] = "error"
        job["error"] = f"{type(e).__name__}: {e}"
        say("JOB FAILED\n" + traceback.format_exc())
    finally:
        job["elapsed"] = JOB["base"] + time.time() - JOB["t_session"]
        save_job(job)
        keep_awake(False)
        JOB["running"] = False
        JOB["live"] = ""
        with LOCK:
            S["state"] = "ready" if MODEL["obj"] is not None else "idle"
        say(f"job {job['id']} finished: {job['status']}")


def _start_job_thread(job):
    with LOCK:
        if S["state"] != "ready" or MODEL["obj"] is None:
            return f"Model not ready (state: {S['state']}). Load a model first."
        if S["max_seq_len"] < 2048:
            return "Reload the model with a context of at least 2048 tokens (4096 recommended) for long jobs."
        S["state"] = "job"
    # free the GPU: unload the planner from Ollama
    if PLAN["model"]:
        try:
            ollama("/api/generate", {"model": PLAN["model"], "keep_alive": 0}, timeout=15)
        except Exception:
            pass
    JOB.update(id=job["id"], stop=False)
    threading.Thread(target=job_worker, args=(job,), daemon=True).start()
    return None


@app.post("/api/job/start")
def api_job_start():
    d = request.get_json(force=True)
    try:
        spec = {"title": (d.get("title") or "Untitled project")[:80], "system_prompt": d.get("system_prompt") or "",
                "task_prompt": (d.get("task_prompt") or "").strip(), "checklist": d.get("checklist") or [],
                "examples": [{"input": str(e["input"]), "output": str(e["output"])} for e in (d.get("examples") or [])]}
        if not spec["task_prompt"]:
            return jsonify(error="The task prompt is empty."), 400
        job = {"id": uuid.uuid4().hex[:8], "spec": spec, "status": "queued", "tokens_done": 0, "chunks": 0,
               "target_tokens": max(50, min(int(d.get("target_tokens") or 1500), 50000)),
               "chunk_tokens": max(16, min(int(d.get("chunk_tokens") or 256), 1024)),
               "temperature": max(0.0, float(d.get("temperature") or 0)),
               "max_hours": max(0.1, float(d.get("max_hours") or 9)), "elapsed": 0.0,
               "created": time.time(), "error": ""}
    except Exception as e:
        return jsonify(error=f"Bad job settings: {e}"), 400
    (JOBS_DIR / job["id"]).mkdir()
    save_job(job)
    err = _start_job_thread(job)
    if err:
        return jsonify(error=err), 409
    return jsonify(ok=True, id=job["id"])


@app.post("/api/job/resume")
def api_job_resume():
    job = load_job(request.get_json(force=True).get("id"))
    if not job:
        return jsonify(error="Unknown job."), 404
    if job["status"] == "done":
        return jsonify(error="That job is already done."), 400
    if JOB["running"]:
        return jsonify(error="A job is already running."), 409
    job["status"] = "queued"
    err = _start_job_thread(job)
    if err:
        return jsonify(error=err), 409
    return jsonify(ok=True)


@app.post("/api/job/stop")
def api_job_stop():
    JOB["stop"] = True
    return jsonify(ok=True)


@app.post("/api/job/review")
def api_job_review():
    jid = request.get_json(force=True).get("id")
    job = load_job(jid)
    if not job:
        return jsonify(error="Unknown job."), 404
    if JOB["review_busy"] or PLAN["busy"]:
        return jsonify(error="The planner is busy."), 409
    out_path = JOBS_DIR / jid / "output.txt"
    if not out_path.exists():
        return jsonify(error="This job has no output yet."), 400

    def run():
        JOB["review_busy"] = True
        JOB["review_error"] = ""
        try:
            out = out_path.read_text(encoding="utf-8")
            if len(out) > 30000:
                out = out[:15000] + "\n[... middle omitted ...]\n" + out[-15000:]
            chk = "\n".join(f"- {c}" for c in job["spec"]["checklist"]) or "- (no checklist given; judge against the task)"
            prompt = ("You are a strict reviewer. A slower model produced the OUTPUT below for the TASK.\n\n"
                      f"TASK:\n{job['spec']['task_prompt']}\n\nCHECKLIST:\n{chk}\n\nOUTPUT:\n{out}\n\n"
                      "Write a markdown review: (1) PASS/FAIL with a one-line reason for every checklist item, "
                      "(2) the three most serious problems with quotes, (3) concrete fixes, (4) an overall verdict "
                      "and score out of 10. Be honest; do not praise by default.")
            review = ollama_chat([{"role": "user", "content": prompt}], keep_alive="2m", num_ctx=16384)
            (JOBS_DIR / jid / "review.md").write_text(review, encoding="utf-8")
        except Exception as e:
            JOB["review_error"] = str(e)
            say("REVIEW FAILED\n" + traceback.format_exc())
        finally:
            JOB["review_busy"] = False

    threading.Thread(target=run, daemon=True).start()
    return jsonify(ok=True)


@app.get("/api/job/<jid>/<which>")
def api_job_download(jid, which):
    job = load_job(jid)
    fn = {"output": "output.txt", "review": "review.md"}.get(which)
    if not job or not fn or not (JOBS_DIR / jid / fn).exists():
        return jsonify(error="Not found."), 404
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", job["spec"]["title"])[:40] or "job"
    return send_file(JOBS_DIR / jid / fn, as_attachment=True, download_name=f"{safe}_{which}{Path(fn).suffix}")


@app.get("/")
def index():
    return send_file(HERE / "index.html")


if __name__ == "__main__":
    port = int(os.environ.get("AIRLLM_DASH_PORT", "7860"))
    say(f"open http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, threaded=True)
