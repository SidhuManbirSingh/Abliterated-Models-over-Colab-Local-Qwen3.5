import base64
import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CONFIG_PATH = os.environ.get("RUNTIME_CONFIG_PATH", "/app/data/runtime_config.json")

STATE = {
    "tunnel_url": os.environ.get("COLAB_TUNNEL_URL", "").rstrip("/"),
    "api_token": os.environ.get("COLAB_API_TOKEN", ""),
    "model_name": os.environ.get(
        "COLAB_MODEL_NAME",
        "hf.co/mradermacher/Qwen2.5-14B-Instruct-abliterated-v2-GGUF:Q4_K_M",
    ),
    "local_ollama_url": os.environ.get("LOCAL_OLLAMA_URL", "http://local-ollama:11434").rstrip("/"),
    "local_model_name": os.environ.get(
        "LOCAL_MODEL_NAME",
        "hf.co/mradermacher/Qwen2.5-7B-Instruct-abliterated-v2-GGUF:Q4_K_M",
    ),
    "backend_mode": os.environ.get("BACKEND_MODE", "auto"),  # auto | colab | local
    "gpu_name": os.environ.get("COLAB_GPU_NAME", "NVIDIA Tesla T4"),
    "vram_used": os.environ.get("COLAB_VRAM_USED", "9.0 / 15.0 GB"),
    "boot_time": os.environ.get("COLAB_BOOT_TIME", "230.1 s"),
    "cost_10m": os.environ.get("COLAB_COST_10M", "~3.3¢ / 10 min"),
    "active_backend": "checking",
    "last_colab_error": "",
}

PERSIST_KEYS = (
    "tunnel_url",
    "api_token",
    "model_name",
    "local_ollama_url",
    "local_model_name",
    "backend_mode",
    "gpu_name",
    "vram_used",
    "boot_time",
    "cost_10m",
)


def load_persisted_config():
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            for k in PERSIST_KEYS:
                if k in saved and saved[k] is not None:
                    STATE[k] = saved[k]
    except Exception:
        pass


def save_persisted_config():
    try:
        os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({k: STATE[k] for k in PERSIST_KEYS}, f, indent=2)
    except Exception:
        pass


load_persisted_config()

HOST = os.environ.get("CHAT_HOST", "127.0.0.1")
PORT = int(os.environ.get("CHAT_PORT", "3080"))

COLAB_ONE_CELL_SCRIPT = r'''# === Private Qwen 14B GPU Backend for Local Chat (1-Cell Launcher) ===
# In Google Colab: Runtime -> Change runtime type -> L4 GPU (24GB) or T4 GPU (15GB), then run this cell!
import os, re, time, json, hmac, base64, secrets, threading, subprocess, urllib.request, http.client
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

MODEL = "hf.co/mradermacher/Qwen2.5-14B-Instruct-abliterated-v2-GGUF:Q4_K_M"
PROXY_PORT = 18432
t0 = time.time()

# 1. Check GPU
gpu_csv = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
).decode().strip()
gpu_name, gpu_total = [x.strip() for x in gpu_csv.split(",", 1)]
print(f"GPU detected: {gpu_name} ({gpu_total})")

# 2. Install & start Ollama on localhost only
if subprocess.run(["which", "ollama"], capture_output=True).returncode != 0:
    subprocess.run("apt-get update -qq && apt-get install -y -qq zstd pciutils && curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)

env = os.environ.copy()
env.update({"OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_KEEP_ALIVE": "60m", "OLLAMA_MAX_LOADED_MODELS": "1"})
subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(30):
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
        break
    except Exception:
        time.sleep(1)

# 3. Pull & warm-load model onto GPU
print(f"Pulling {MODEL} ...")
subprocess.run(["ollama", "pull", MODEL], env=env, check=True)
req = urllib.request.Request(
    "http://127.0.0.1:11434/api/generate",
    data=json.dumps({"model": MODEL, "prompt": "Hi", "stream": False, "options": {"num_predict": 2, "num_ctx": 4096}}).encode(),
    headers={"Content-Type": "application/json"},
)
urllib.request.urlopen(req, timeout=240).read()
boot_s = round(time.time() - t0, 1)
mem_csv = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]).decode().strip()
used_mb, tot_mb = [float(x.strip()) for x in mem_csv.split(",")]
vram_str = f"{used_mb/1024:.1f} / {tot_mb/1024:.1f} GB"
cost_str = "~8.0¢ / 10 min" if "L4" in gpu_name else ("~3.3¢ / 10 min" if "T4" in gpu_name else "Colab CU")

# 4. Private 256-bit Bearer Token Proxy + Cloudflare Tunnel
API_TOKEN = secrets.token_urlsafe(32)
class AuthProxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _handle(self):
        if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {API_TOKEN}"):
            b = b'{"error":"Unauthorized"}'
            self.send_response(401); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n) if n > 0 else None
        c = http.client.HTTPConnection("127.0.0.1", 11434, timeout=300)
        hdrs = {"Content-Type": self.headers["Content-Type"]} if self.headers.get("Content-Type") else {}
        c.request(self.command, self.path, body=body, headers=hdrs)
        r = c.getresponse()
        self.send_response(r.status)
        chunked = False
        for k, v in r.getheaders():
            if k.lower() in ("transfer-encoding", "connection", "keep-alive"):
                if k.lower() == "transfer-encoding" and "chunked" in v.lower(): chunked = True
                continue
            self.send_header(k, v)
        if chunked: self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            while True:
                ch = r.read(4096)
                if not ch: break
                self.wfile.write((f"{len(ch):x}\r\n".encode() + ch + b"\r\n") if chunked else ch)
                self.wfile.flush()
            if chunked: self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        finally:
            c.close()
    do_GET = do_POST = do_OPTIONS = _handle

ThreadingHTTPServer(("127.0.0.1", PROXY_PORT), AuthProxy)
srv = ThreadingHTTPServer(("127.0.0.1", PROXY_PORT + 1), AuthProxy) if False else None
'''

# Clean launcher script with live progress & fast tunnel startup
COLAB_ONE_CELL_SCRIPT = r'''# === Private Qwen 14B GPU Launcher for Local Chat ===
# In Google Colab: Runtime -> Change runtime type -> L4 GPU (24GB) or T4 GPU (15GB), then Run!
import os, re, time, json, hmac, base64, secrets, threading, subprocess, urllib.request, http.client
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

MODEL = "hf.co/mradermacher/Qwen2.5-14B-Instruct-abliterated-v2-GGUF:Q4_K_M"
PROXY_PORT = 18432
t0 = time.time()

def log(msg):
    print(f"[{time.time()-t0:5.1f}s] {msg}", flush=True)

log("[1/4] Checking GPU...")
gpu_csv = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip()
gpu_name, gpu_total = [x.strip() for x in gpu_csv.split(",", 1)]
log(f"GPU detected: {gpu_name} ({gpu_total})")

log("[2/4] Installing & starting Ollama (localhost only)...")
env = os.environ.copy()
env.update({
    "DEBIAN_FRONTEND": "noninteractive",
    "OLLAMA_HOST": "127.0.0.1:11434",
    "OLLAMA_KEEP_ALIVE": "60m",
    "OLLAMA_MAX_LOADED_MODELS": "1",
})
if subprocess.run(["which", "ollama"], capture_output=True).returncode != 0:
    subprocess.run("apt-get update -qq && apt-get install -y -qq zstd pciutils && curl -fsSL https://ollama.com/install.sh | sh", shell=True, env=env, check=True)

subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(30):
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2); break
    except Exception:
        time.sleep(1)
log("Ollama server ready.")

log(f"[3/4] Pulling {MODEL} (~9.5 GB, live progress)...")
pull_req = urllib.request.Request(
    "http://127.0.0.1:11434/api/pull",
    data=json.dumps({"name": MODEL, "stream": True}).encode(),
    headers={"Content-Type": "application/json"},
)
last_pct = -10
with urllib.request.urlopen(pull_req, timeout=900) as resp:
    for raw in resp:
        if not raw.strip(): continue
        obj = json.loads(raw.decode())
        if obj.get("total") and obj.get("completed") is not None:
            pct = int(obj["completed"] * 100 / obj["total"])
            if pct >= last_pct + 10 or pct == 100:
                last_pct = pct
                gb_done = obj["completed"] / (1024**3)
                gb_tot = obj["total"] / (1024**3)
                log(f"  Downloading: {pct}% ({gb_done:.2f} / {gb_tot:.2f} GB)")
        elif obj.get("status") in ("verifying sha256 digest", "writing manifest", "success"):
            log(f"  Status: {obj['status']}")

log("[4/4] Starting private 256-bit Bearer proxy & Cloudflare tunnel...")
API_TOKEN = secrets.token_urlsafe(32)
class AuthProxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _handle(self):
        if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {API_TOKEN}"):
            b = b'{"error":"Unauthorized"}'
            self.send_response(401); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n) if n > 0 else None
        c = http.client.HTTPConnection("127.0.0.1", 11434, timeout=300)
        hdrs = {"Content-Type": self.headers["Content-Type"]} if self.headers.get("Content-Type") else {}
        c.request(self.command, self.path, body=body, headers=hdrs)
        r = c.getresponse()
        self.send_response(r.status)
        chunked = False
        for k, v in r.getheaders():
            if k.lower() in ("transfer-encoding", "connection", "keep-alive"):
                if k.lower() == "transfer-encoding" and "chunked" in v.lower(): chunked = True
                continue
            self.send_header(k, v)
        if chunked: self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            while True:
                ch = r.read(4096)
                if not ch: break
                self.wfile.write((f"{len(ch):x}\r\n".encode() + ch + b"\r\n") if chunked else ch)
                self.wfile.flush()
            if chunked: self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        finally:
            c.close()
    do_GET = do_POST = do_OPTIONS = _handle

srv = ThreadingHTTPServer(("127.0.0.1", PROXY_PORT), AuthProxy)
threading.Thread(target=srv.serve_forever, daemon=True).start()

if not os.path.exists("/usr/local/bin/cloudflared"):
    subprocess.run("curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared", shell=True, check=True)
cf_log = open("/tmp/cloudflared.log", "w+")
subprocess.Popen(["/usr/local/bin/cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PROXY_PORT}"], stdout=cf_log, stderr=subprocess.STDOUT)

tunnel_url = None
for _ in range(40):
    time.sleep(1)
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/tmp/cloudflared.log").read())
    if m: tunnel_url = m.group(0); break
assert tunnel_url, "Failed to get tunnel URL"
time.sleep(2)

# Warm-load model onto GPU in background so Connect Link appears immediately
def warmup():
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps({"model": MODEL, "prompt": "Hi", "stream": False, "options": {"num_predict": 2, "num_ctx": 4096}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=240).read()
    except Exception:
        pass
threading.Thread(target=warmup, daemon=True).start()

boot_s = round(time.time() - t0, 1)
tot_gb = float(re.sub(r"[^0-9.]", "", gpu_total)) / 1024.0
vram_str = f"~9.0 / {tot_gb:.1f} GB"
cost_str = "~8.0¢ / 10 min" if "L4" in gpu_name else ("~3.3¢ / 10 min" if "T4" in gpu_name else "Colab CU")

bundle = {"tunnel_url": tunnel_url, "api_token": API_TOKEN, "model_name": MODEL, "gpu_name": gpu_name, "vram_used": vram_str, "boot_time": f"{boot_s} s", "cost_10m": cost_str}
b64 = base64.urlsafe_b64encode(json.dumps(bundle).encode()).decode()
print("\n" + "="*62)
print("READY! 1-Click Connect Link (click to auto-connect local chat):")
print(f"http://127.0.0.1:3080/?connect={b64}")
print("\nOr paste this Connect Code into 'Connect Colab GPU' modal:")
print(b64)
print("="*62, flush=True)
'''


def probe_colab(url=None, token=None, timeout=5):
    u = (url if url is not None else STATE["tunnel_url"]).rstrip("/")
    t = token if token is not None else STATE["api_token"]
    if not u:
        return False, "No Colab tunnel URL configured"
    req = urllib.request.Request(
        f"{u}/api/tags",
        headers={"Authorization": f"Bearer {t}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return True, "online"
            return False, f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"
    except Exception as e:
        return False, str(e)


def probe_local(timeout=3):
    if not STATE["local_ollama_url"]:
        return False, []
    try:
        with urllib.request.urlopen(f"{STATE['local_ollama_url']}/api/tags", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            return True, models
    except Exception:
        return False, []


def get_live_status():
    colab_ok, colab_msg = (False, "skipped")
    if STATE["backend_mode"] in ("auto", "colab"):
        colab_ok, colab_msg = probe_colab()
        STATE["last_colab_error"] = "" if colab_ok else colab_msg
    local_ok, local_models = probe_local()

    if STATE["backend_mode"] == "local":
        active = "local" if local_ok else "offline"
    elif STATE["backend_mode"] == "colab":
        active = "colab" if colab_ok else "offline"
    else:
        if colab_ok:
            active = "colab"
        elif local_ok:
            active = "local"
        else:
            active = "offline"

    STATE["active_backend"] = active
    return {
        "active_backend": active,
        "backend_mode": STATE["backend_mode"],
        "colab_online": colab_ok,
        "last_colab_error": STATE["last_colab_error"],
        "local_online": local_ok,
        "local_models": local_models,
        "tunnel_url": STATE["tunnel_url"],
        "model_name": STATE["model_name"],
        "local_ollama_url": STATE["local_ollama_url"],
        "local_model_name": STATE["local_model_name"],
        "gpu_name": STATE["gpu_name"] if active == "colab" else "Local PC (Docker Ollama)",
        "vram_used": STATE["vram_used"] if active == "colab" else "Local RAM",
        "boot_time": STATE["boot_time"],
        "cost_10m": STATE["cost_10m"] if active == "colab" else "0¢ (Local)",
    }


def decode_connect_code(code_str):
    raw = code_str.strip()
    if raw.startswith("{"):
        return json.loads(raw)
    if "?connect=" in raw:
        raw = raw.split("?connect=", 1)[1].split("&", 1)[0]
    padded = raw + "=" * (-len(raw) % 4)
    return json.loads(base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8"))


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Private Qwen Chat</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root,
  [data-theme="dark"] {
    --bg: #000000;
    --surface: #141416;
    --surface-hover: #1e1e22;
    --pill: #1a1a1d;
    --pill-border: #2c2c30;
    --border: #222226;
    --text: #f5f5f7;
    --text-secondary: #8e8e93;
    --user-bubble: #1c1c1e;
    --code-bg: #111113;
    --accent: #0a84ff;
    --accent-hover: #2997ff;
    --green: #30d158;
    --green-bg: rgba(48, 209, 88, 0.12);
    --amber: #ff9f0a;
    --amber-bg: rgba(255, 159, 10, 0.14);
    --red: #ff453a;
    --red-bg: rgba(255, 69, 58, 0.14);
    --shadow: 0 8px 32px rgba(0, 0, 0, 0.55);
  }

  [data-theme="light"] {
    --bg: #ffffff;
    --surface: #f5f5f7;
    --surface-hover: #ebebef;
    --pill: #f5f5f7;
    --pill-border: #d8d8dc;
    --border: #e5e5ea;
    --text: #1d1d1f;
    --text-secondary: #6e6e73;
    --user-bubble: #f0f0f5;
    --code-bg: #f5f5f7;
    --accent: #0071e3;
    --accent-hover: #0077ed;
    --green: #1f8a3c;
    --green-bg: rgba(31, 138, 60, 0.1);
    --amber: #b25000;
    --amber-bg: rgba(255, 159, 10, 0.14);
    --red: #d70015;
    --red-bg: rgba(215, 0, 21, 0.1);
    --shadow: 0 8px 28px rgba(0, 0, 0, 0.08);
  }

  * { box-sizing: border-box; }

  html, body {
    margin: 0;
    padding: 0;
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    transition: background 0.2s ease, color 0.2s ease;
  }

  body { display: flex; flex-direction: column; overflow: hidden; }

  header {
    height: 56px;
    padding: 0 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-shrink: 0;
    z-index: 10;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 14px;
    font-weight: 500;
    letter-spacing: -0.01em;
    color: var(--text);
  }

  .status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 8px var(--green);
  }
  .status-dot.local { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .status-dot.offline { background: var(--red); box-shadow: 0 0 8px var(--red); }

  .top-actions { display: flex; align-items: center; gap: 8px; }

  .icon-btn {
    height: 34px;
    padding: 0 12px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: transparent;
    color: var(--text-secondary);
    font-family: inherit;
    font-size: 12.5px;
    font-weight: 500;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
    transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
  }

  .icon-btn:hover { background: var(--surface-hover); color: var(--text); border-color: var(--pill-border); }

  .icon-btn.colab-cta {
    background: var(--accent);
    color: #fff;
    border-color: transparent;
  }
  .icon-btn.colab-cta:hover { background: var(--accent-hover); color: #fff; }

  .info-bar {
    display: flex;
    align-items: center;
    justify-content: center;
    flex-wrap: wrap;
    gap: 8px;
    padding: 4px 20px 10px;
    font-size: 12px;
    color: var(--text-secondary);
  }

  .chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--border);
    letter-spacing: -0.005em;
  }
  .chip strong { color: var(--text); font-weight: 500; }
  .chip.private { color: var(--green); background: var(--green-bg); border-color: transparent; font-weight: 500; }
  .chip.fallback { color: var(--amber); background: var(--amber-bg); border-color: transparent; font-weight: 500; cursor: pointer; }
  .chip.offline { color: var(--red); background: var(--red-bg); border-color: transparent; font-weight: 500; cursor: pointer; }

  main { flex: 1; display: flex; flex-direction: column; overflow: hidden; position: relative; }
  main.empty { justify-content: center; align-items: center; padding-bottom: 10vh; }
  main.empty #chat { display: none; }

  .hero {
    display: none;
    flex-direction: column;
    align-items: center;
    width: 100%;
    max-width: 720px;
    padding: 0 20px;
    margin-bottom: 24px;
    text-align: center;
  }
  main.empty .hero { display: flex; }
  .hero h1 { margin: 0; font-size: 30px; font-weight: 500; letter-spacing: -0.025em; color: var(--text); }

  #chat {
    flex: 1;
    width: 100%;
    max-width: 760px;
    margin: 0 auto;
    padding: 20px 20px 28px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 22px;
  }

  .msg { display: flex; flex-direction: column; gap: 6px; max-width: 100%; animation: fadeIn 0.16s ease; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }
  .msg.user { align-items: flex-end; }
  .msg.user .bubble {
    background: var(--user-bubble);
    color: var(--text);
    padding: 11px 16px;
    border-radius: 20px;
    max-width: 80%;
    font-size: 15px;
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .msg.assistant { align-items: flex-start; }
  .msg.assistant .bubble { color: var(--text); font-size: 15px; line-height: 1.65; width: 100%; word-break: break-word; }
  .msg.assistant .meta-tag { font-size: 11px; color: var(--text-secondary); }
  .msg.assistant .bubble p { margin: 0 0 10px; }
  .msg.assistant .bubble p:last-child { margin-bottom: 0; }
  .msg.assistant .bubble pre {
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
    overflow-x: auto;
    font-family: "SF Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
    line-height: 1.5;
    margin: 10px 0;
  }
  .msg.assistant .bubble code {
    font-family: "SF Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.9em;
    background: var(--surface);
    padding: 2px 5px;
    border-radius: 5px;
  }
  .msg.assistant .bubble pre code { background: transparent; padding: 0; }

  .composer-wrap { width: 100%; max-width: 720px; margin: 0 auto; padding: 0 20px 22px; flex-shrink: 0; }
  main.empty .composer-wrap { padding-bottom: 0; }

  .composer {
    display: flex;
    align-items: flex-end;
    gap: 10px;
    background: var(--pill);
    border: 1px solid var(--pill-border);
    border-radius: 28px;
    padding: 8px 10px 8px 14px;
    box-shadow: var(--shadow);
    transition: border-color 0.15s ease, background 0.2s ease;
  }
  .composer:focus-within { border-color: var(--text-secondary); }

  .plus-btn {
    width: 34px; height: 34px; border-radius: 50%; border: none; background: transparent;
    color: var(--text-secondary); display: inline-flex; align-items: center; justify-content: center; cursor: pointer; flex-shrink: 0;
  }
  .plus-btn:hover { background: var(--surface-hover); color: var(--text); }

  textarea {
    flex: 1; border: none; background: transparent; color: var(--text); font-family: inherit;
    font-size: 15px; line-height: 1.45; padding: 6px 2px; resize: none; outline: none; max-height: 180px; min-height: 34px;
  }
  textarea::placeholder { color: var(--text-secondary); }

  .send-btn {
    width: 34px; height: 34px; border-radius: 50%; border: none; background: var(--accent); color: #ffffff;
    display: inline-flex; align-items: center; justify-content: center; cursor: pointer; flex-shrink: 0;
  }
  .send-btn:hover:not(:disabled) { background: var(--accent-hover); }
  .send-btn:disabled { opacity: 0.4; cursor: not-allowed; }

  .hero-footer {
    display: none; margin-top: 18px; width: 100%; max-width: 720px; padding: 0 28px;
    justify-content: center; flex-wrap: wrap; gap: 10px;
  }
  main.empty .hero-footer { display: flex; }

  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(0, 0, 0, 0.58); backdrop-filter: blur(8px);
    display: none; align-items: center; justify-content: center; z-index: 100; padding: 20px;
  }
  .modal-backdrop.open { display: flex; }

  .modal {
    width: 100%; max-width: 520px; background: var(--surface); border: 1px solid var(--pill-border);
    border-radius: 18px; padding: 22px; box-shadow: var(--shadow); max-height: 90vh; overflow-y: auto;
  }
  .modal h2 { margin: 0 0 8px; font-size: 17px; font-weight: 600; letter-spacing: -0.015em; }
  .modal p.sub { margin: 0 0 14px; font-size: 13px; color: var(--text-secondary); line-height: 1.45; }

  .step-box {
    background: var(--bg); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; margin-bottom: 12px;
  }
  .step-title { font-size: 12.5px; font-weight: 600; margin-bottom: 8px; color: var(--text); }
  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; }

  .field { margin-bottom: 12px; }
  .field label { display: block; font-size: 12px; color: var(--text-secondary); margin-bottom: 5px; }
  .field input, .field select, .field textarea {
    width: 100%; padding: 9px 12px; border-radius: 10px; border: 1px solid var(--pill-border);
    background: var(--bg); color: var(--text); font-family: inherit; font-size: 13px; outline: none;
  }
  .modal-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 14px; }
  .btn-primary {
    background: var(--accent); color: #fff; border: none; border-radius: 999px;
    padding: 8px 16px; font-family: inherit; font-size: 13px; font-weight: 500; cursor: pointer;
  }
  .btn-primary:hover { background: var(--accent-hover); }
  .status-msg { font-size: 12.5px; margin-top: 8px; min-height: 18px; }
  .status-msg.ok { color: var(--green); }
  .status-msg.err { color: var(--red); }

  .toast {
    position: fixed; bottom: 24px; right: 24px; background: var(--surface); border: 1px solid var(--pill-border);
    color: var(--text); padding: 10px 16px; border-radius: 12px; font-size: 13px; box-shadow: var(--shadow);
    display: none; z-index: 200;
  }
  .toast.show { display: block; }
</style>
</head>
<body>
  <header>
    <div class="brand">
      <span class="status-dot" id="statusDot"></span>
      <span>Qwen 2.5</span>
      <span style="color:var(--text-secondary);font-weight:400;" id="brandSub">Private</span>
    </div>
    <div class="top-actions">
      <button class="icon-btn colab-cta" id="colabBtn" onclick="openColabModal()" title="Connect a Google Colab GPU for faster 14B inference">
        <span>⚡ Connect Colab GPU</span>
      </button>
      <button class="icon-btn" id="themeBtn" onclick="toggleTheme()" title="Switch Light / Dark Mode">
        <span id="themeIcon">☀️</span>
        <span id="themeLabel">Light</span>
      </button>
      <button class="icon-btn" onclick="openSettings()" title="Backend & Fallback Settings">Settings</button>
      <button class="icon-btn" onclick="clearChat()" title="New Chat">New chat</button>
    </div>
  </header>

  <div class="info-bar" id="infoBar">
    <span class="chip private" id="backendChip" onclick="openColabModal()">Checking backend...</span>
    <span class="chip">Compute <strong id="metaGpu">...</strong></span>
    <span class="chip">Memory <strong id="metaVram">...</strong></span>
    <span class="chip">Cost <strong id="metaCost">...</strong></span>
  </div>

  <main id="mainEl" class="empty">
    <div class="hero">
      <h1>How can I help, Manbir?</h1>
    </div>

    <div id="chat"></div>

    <div class="composer-wrap">
      <div class="composer">
        <button class="plus-btn" onclick="clearChat()" title="New conversation">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
        </button>
        <textarea id="prompt" rows="1" placeholder="Ask Qwen privately..."></textarea>
        <button class="send-btn" id="sendBtn" onclick="sendMessage()" title="Send message">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg>
        </button>
      </div>
    </div>

    <div class="hero-footer">
      <span id="footerHint" style="font-size:12.5px;color:var(--text-secondary);">Auto-fallback enabled: Colab GPU (14B) when connected &rarr; Local PC (7B) when offline</span>
    </div>
  </main>

  <!-- Connect Google Colab GPU Modal -->
  <div class="modal-backdrop" id="colabModal" onclick="if(event.target===this)closeColabModal()">
    <div class="modal">
      <h2>Connect Google Colab GPU</h2>
      <p class="sub">Boost performance by connecting an L4 (24 GB) or T4 (15 GB) GPU in Google Colab. Your local PC fallback stays ready automatically if Colab disconnects.</p>

      <div class="step-box">
        <div class="step-title">Step 1 — Launch in Google Colab</div>
        <div class="btn-row">
          <button class="btn-primary" onclick="copyColabScript()">📋 Copy 1-Cell Colab Script</button>
          <a class="icon-btn" href="https://colab.research.google.com/#create=true" target="_blank" rel="noopener" style="text-decoration:none;">Open New Colab Notebook ↗</a>
        </div>
        <div style="font-size:12px;color:var(--text-secondary);margin-top:8px;">
          In Colab: <strong>Runtime → Change runtime type → L4 or T4 GPU</strong>, paste the script (or upload <code>E:\qwen\colab_qwen_gpu.ipynb</code>), and click <strong>Run</strong>.
        </div>
      </div>

      <div class="step-box">
        <div class="step-title">Step 2 — Connect Automatically or Paste Code</div>
        <div class="field" style="margin-bottom:8px;">
          <label>Paste Connect Code or 1-Click Link printed by Colab (or just click the link directly in Colab!)</label>
          <input id="colabCodeInput" type="text" placeholder="Paste Connect Code or http://127.0.0.1:3080/?connect=..." />
        </div>
        <div id="colabStatusMsg" class="status-msg"></div>
      </div>

      <div class="modal-actions">
        <button class="icon-btn" onclick="closeColabModal()">Close</button>
        <button class="btn-primary" id="connectColabBtn" onclick="connectColab()">Test &amp; Connect GPU</button>
      </div>
    </div>
  </div>

  <!-- Advanced Settings Modal -->
  <div class="modal-backdrop" id="settingsModal" onclick="if(event.target===this)closeSettings()">
    <div class="modal">
      <h2>Backend &amp; Fallback Settings</h2>
      <div class="field">
        <label>Routing Mode</label>
        <select id="cfgMode">
          <option value="auto">Auto (Colab GPU &rarr; Local PC Fallback)</option>
          <option value="colab">Colab GPU Only</option>
          <option value="local">Local PC Only</option>
        </select>
      </div>
      <div class="field">
        <label>Colab Tunnel URL</label>
        <input id="cfgUrl" type="text" placeholder="https://....trycloudflare.com" />
      </div>
      <div class="field">
        <label>Colab Bearer API Token</label>
        <input id="cfgToken" type="password" placeholder="Leave blank to keep current token" />
      </div>
      <div class="field">
        <label>Colab Model</label>
        <input id="cfgModel" type="text" />
      </div>
      <div class="field">
        <label>Local Ollama URL</label>
        <input id="cfgLocalUrl" type="text" placeholder="http://local-ollama:11434" />
      </div>
      <div class="field">
        <label>Local Fallback Model</label>
        <input id="cfgLocalModel" type="text" />
      </div>
      <div class="modal-actions">
        <button class="icon-btn" onclick="closeSettings()">Cancel</button>
        <button class="btn-primary" onclick="saveSettings()">Save</button>
      </div>
    </div>
  </div>

  <div class="toast" id="toast"></div>

<script>
const mainEl = document.getElementById("mainEl");
const chatEl = document.getElementById("chat");
const promptEl = document.getElementById("prompt");
const sendBtn = document.getElementById("sendBtn");
let messages = [];

function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 3500);
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("qwen_theme", theme);
  document.getElementById("themeIcon").textContent = theme === "dark" ? "☀️" : "🌙";
  document.getElementById("themeLabel").textContent = theme === "dark" ? "Light" : "Dark";
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  applyTheme(cur === "dark" ? "light" : "dark");
}

applyTheme(localStorage.getItem("qwen_theme") || "dark");

// Handle 1-click ?connect=<base64> URL from Colab
async function handleAutoConnectParam() {
  const params = new URLSearchParams(window.location.search);
  const code = params.get("connect");
  if (!code) return;
  window.history.replaceState({}, document.title, "/");
  showToast("Connecting to Google Colab GPU...");
  try {
    const res = await fetch("/api/colab/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code }),
    });
    const data = await res.json();
    if (res.ok && data.ok) {
      showToast("Connected to Colab GPU: " + (data.gpu_name || "Online"));
      refreshStatus();
    } else {
      showToast("Colab connect failed: " + (data.error || "Check tunnel"));
    }
  } catch (e) {
    showToast("Colab connect error: " + e.message);
  }
}

async function refreshStatus() {
  try {
    const info = await (await fetch("/api/status")).json();
    const chip = document.getElementById("backendChip");
    const dot = document.getElementById("statusDot");
    const sub = document.getElementById("brandSub");
    const colabBtn = document.getElementById("colabBtn");
    dot.className = "status-dot";
    if (info.active_backend === "colab") {
      chip.className = "chip private";
      chip.textContent = "Colab GPU • Private Tunnel";
      sub.textContent = "Colab GPU";
      colabBtn.className = "icon-btn";
      colabBtn.innerHTML = "<span>⚡ Colab Connected</span>";
    } else if (info.active_backend === "local") {
      chip.className = "chip fallback";
      dot.classList.add("local");
      chip.textContent = info.colab_online === false && info.backend_mode === "auto"
        ? "Colab Down → Local PC Fallback"
        : "Local PC • Private Ollama";
      sub.textContent = "Local PC";
      colabBtn.className = "icon-btn colab-cta";
      colabBtn.innerHTML = "<span>⚡ Connect Colab GPU</span>";
    } else {
      chip.className = "chip offline";
      dot.classList.add("offline");
      chip.textContent = "Backend Offline";
      sub.textContent = "Offline";
      colabBtn.className = "icon-btn colab-cta";
      colabBtn.innerHTML = "<span>⚡ Connect Colab GPU</span>";
    }
    document.getElementById("metaGpu").textContent = info.gpu_name;
    document.getElementById("metaVram").textContent = info.vram_used;
    document.getElementById("metaCost").textContent = info.cost_10m;
    document.getElementById("cfgMode").value = info.backend_mode || "auto";
    document.getElementById("cfgUrl").value = info.tunnel_url || "";
    document.getElementById("cfgModel").value = info.model_name || "";
    document.getElementById("cfgLocalUrl").value = info.local_ollama_url || "";
    document.getElementById("cfgLocalModel").value = info.local_model_name || "";
  } catch (_) {}
}

handleAutoConnectParam().then(refreshStatus);
setInterval(refreshStatus, 20000);

function openColabModal() {
  document.getElementById("colabStatusMsg").textContent = "";
  document.getElementById("colabStatusMsg").className = "status-msg";
  document.getElementById("colabModal").classList.add("open");
}
function closeColabModal() { document.getElementById("colabModal").classList.remove("open"); }

async function copyColabScript() {
  try {
    const data = await (await fetch("/api/colab/script")).json();
    await navigator.clipboard.writeText(data.script);
    showToast("1-Cell Colab GPU script copied to clipboard!");
  } catch (e) {
    showToast("Copy failed: " + e.message);
  }
}

async function connectColab() {
  const code = document.getElementById("colabCodeInput").value.trim();
  const statusEl = document.getElementById("colabStatusMsg");
  const btn = document.getElementById("connectColabBtn");
  if (!code) {
    statusEl.className = "status-msg err";
    statusEl.textContent = "Paste the Connect Code or 1-Click Link from Colab first.";
    return;
  }
  btn.disabled = true;
  statusEl.className = "status-msg";
  statusEl.textContent = "Testing private Bearer connection to Colab...";
  try {
    const res = await fetch("/api/colab/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code }),
    });
    const data = await res.json();
    if (res.ok && data.ok) {
      statusEl.className = "status-msg ok";
      statusEl.textContent = "Connected! Switching to " + (data.gpu_name || "Colab GPU") + ".";
      document.getElementById("colabCodeInput").value = "";
      refreshStatus();
      setTimeout(closeColabModal, 900);
    } else {
      statusEl.className = "status-msg err";
      statusEl.textContent = data.error || "Could not connect to Colab tunnel.";
    }
  } catch (e) {
    statusEl.className = "status-msg err";
    statusEl.textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
  }
}

function openSettings() { document.getElementById("settingsModal").classList.add("open"); }
function closeSettings() { document.getElementById("settingsModal").classList.remove("open"); }

async function saveSettings() {
  const body = {
    backend_mode: document.getElementById("cfgMode").value,
    tunnel_url: document.getElementById("cfgUrl").value.trim(),
    api_token: document.getElementById("cfgToken").value.trim(),
    model_name: document.getElementById("cfgModel").value.trim(),
    local_ollama_url: document.getElementById("cfgLocalUrl").value.trim(),
    local_model_name: document.getElementById("cfgLocalModel").value.trim(),
  };
  await fetch("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  document.getElementById("cfgToken").value = "";
  closeSettings();
  refreshStatus();
  showToast("Settings saved");
}

function escapeHtml(str) {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function renderMarkdown(text) {
  const escaped = escapeHtml(text);
  const parts = escaped.split(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g);
  let html = "";
  for (let i = 0; i < parts.length; i += 3) {
    let seg = parts[i]
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");
    const paragraphs = seg.split(/\n{2,}/).map(p => p.trim()).filter(Boolean);
    html += paragraphs.map(p => "<p>" + p.replace(/\n/g, "<br>") + "</p>").join("");
    if (i + 2 < parts.length) {
      html += "<pre><code>" + parts[i + 2] + "</code></pre>";
    }
  }
  return html || "<p></p>";
}

function appendBubble(role, text) {
  mainEl.classList.remove("empty");
  const wrap = document.createElement("div");
  wrap.className = "msg " + role;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (role === "user") bubble.textContent = text;
  else bubble.innerHTML = renderMarkdown(text);
  wrap.appendChild(bubble);
  const tag = document.createElement("div");
  tag.className = "meta-tag";
  if (role === "assistant") wrap.appendChild(tag);
  chatEl.appendChild(wrap);
  chatEl.scrollTop = chatEl.scrollHeight;
  return { bubble, tag };
}

function clearChat() {
  messages = [];
  chatEl.innerHTML = "";
  mainEl.classList.add("empty");
  promptEl.focus();
}

promptEl.addEventListener("input", () => {
  promptEl.style.height = "auto";
  promptEl.style.height = Math.min(promptEl.scrollHeight, 180) + "px";
});

promptEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

async function sendMessage() {
  const text = promptEl.value.trim();
  if (!text || sendBtn.disabled) return;
  promptEl.value = "";
  promptEl.style.height = "auto";
  messages.push({ role: "user", content: text });
  appendBubble("user", text);

  const { bubble: botBubble, tag } = appendBubble("assistant", "Thinking...");
  sendBtn.disabled = true;
  let full = "";

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages }),
    });
    const usedBackend = resp.headers.get("X-Backend-Used") || "";
    const usedModel = resp.headers.get("X-Model-Used") || "";
    if (!resp.ok) {
      botBubble.textContent = "Error: HTTP " + resp.status + " " + (await resp.text());
      return;
    }
    if (usedBackend) {
      tag.textContent = (usedBackend === "local" ? "Local PC Fallback" : "Colab GPU") + (usedModel ? " • " + usedModel : "");
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    botBubble.innerHTML = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        try {
          const obj = JSON.parse(line);
          if (obj.message && obj.message.content) {
            full += obj.message.content;
            botBubble.innerHTML = renderMarkdown(full);
            chatEl.scrollTop = chatEl.scrollHeight;
          }
        } catch (_) {}
      }
    }
    messages.push({ role: "assistant", content: full });
    refreshStatus();
  } catch (err) {
    botBubble.textContent = "Connection error: " + err.message;
  } finally {
    sendBtn.disabled = false;
    promptEl.focus();
  }
}
</script>
</body>
</html>
"""


def open_ollama_stream(base_url, model_name, messages, api_token="", timeout=300):
    payload = json.dumps(
        {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "options": {"num_ctx": 4096},
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"
    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers=headers,
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout)


class ChatHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            self._send_json(200, {"status": "ok", "backend_mode": STATE["backend_mode"]})
        elif self.path in ("/api/info", "/api/status"):
            self._send_json(200, get_live_status())
        elif self.path == "/api/colab/script":
            self._send_json(200, {"script": COLAB_ONE_CELL_SCRIPT})
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        req_json = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

        if self.path == "/api/colab/connect":
            try:
                bundle = decode_connect_code(req_json.get("code", ""))
                url = bundle.get("tunnel_url", "").rstrip("/")
                token = bundle.get("api_token", "")
                if not url or not token:
                    self._send_json(400, {"ok": False, "error": "Connect code is missing tunnel_url or api_token."})
                    return
                ok, msg = probe_colab(url=url, token=token, timeout=8)
                if not ok:
                    self._send_json(502, {"ok": False, "error": f"Colab tunnel unreachable ({msg}). Make sure the Colab cell is still running."})
                    return
                STATE["tunnel_url"] = url
                STATE["api_token"] = token
                if bundle.get("model_name"):
                    STATE["model_name"] = bundle["model_name"]
                if bundle.get("gpu_name"):
                    STATE["gpu_name"] = bundle["gpu_name"]
                if bundle.get("vram_used"):
                    STATE["vram_used"] = bundle["vram_used"]
                if bundle.get("boot_time"):
                    STATE["boot_time"] = bundle["boot_time"]
                if bundle.get("cost_10m"):
                    STATE["cost_10m"] = bundle["cost_10m"]
                STATE["backend_mode"] = "auto"
                STATE["active_backend"] = "colab"
                STATE["last_colab_error"] = ""
                save_persisted_config()
                self._send_json(200, {"ok": True, "gpu_name": STATE["gpu_name"], "vram_used": STATE["vram_used"]})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": f"Invalid Connect Code: {e}"})
            return

        if self.path == "/api/config":
            if req_json.get("backend_mode") in ("auto", "colab", "local"):
                STATE["backend_mode"] = req_json["backend_mode"]
            if "tunnel_url" in req_json:
                STATE["tunnel_url"] = req_json["tunnel_url"].rstrip("/")
            if req_json.get("api_token"):
                STATE["api_token"] = req_json["api_token"]
            if req_json.get("model_name"):
                STATE["model_name"] = req_json["model_name"]
            if req_json.get("local_ollama_url"):
                STATE["local_ollama_url"] = req_json["local_ollama_url"].rstrip("/")
            if req_json.get("local_model_name"):
                STATE["local_model_name"] = req_json["local_model_name"]
            save_persisted_config()
            self._send_json(200, {"ok": True})
            return

        if self.path != "/api/chat":
            self.send_error(404)
            return

        messages = req_json.get("messages", [])
        mode = STATE["backend_mode"]
        resp = None
        used_backend = None
        used_model = None
        colab_err = None

        if mode in ("auto", "colab") and STATE["tunnel_url"]:
            try:
                resp = open_ollama_stream(
                    STATE["tunnel_url"],
                    STATE["model_name"],
                    messages,
                    api_token=STATE["api_token"],
                    timeout=12 if mode == "auto" else 300,
                )
                used_backend = "colab"
                used_model = STATE["model_name"]
                STATE["active_backend"] = "colab"
                STATE["last_colab_error"] = ""
            except urllib.error.HTTPError as e:
                colab_err = f"Colab HTTP {e.code}"
                STATE["last_colab_error"] = colab_err
                if mode == "colab":
                    err_body = e.read() or colab_err.encode("utf-8")
                    self.send_response(e.code)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.end_headers()
                    self.wfile.write(err_body)
                    return
            except Exception as e:
                colab_err = f"Colab error: {e}"
                STATE["last_colab_error"] = colab_err
                if mode == "colab":
                    err_body = colab_err.encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.end_headers()
                    self.wfile.write(err_body)
                    return

        if resp is None and mode in ("auto", "local") and STATE["local_ollama_url"]:
            try:
                resp = open_ollama_stream(
                    STATE["local_ollama_url"],
                    STATE["local_model_name"],
                    messages,
                    timeout=300,
                )
                used_backend = "local"
                used_model = STATE["local_model_name"]
                STATE["active_backend"] = "local"
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="ignore")
                msg = f"Local fallback HTTP {e.code}: {detail}"
                if colab_err:
                    msg = f"{colab_err} | {msg}"
                err_body = msg.encode("utf-8")
                self.send_response(e.code)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
                return
            except Exception as e:
                msg = f"Local fallback error: {e}"
                if colab_err:
                    msg = f"{colab_err} | {msg}"
                err_body = msg.encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
                return

        if resp is None:
            err_body = b"No backend available (configure Colab or Local Ollama)."
            self.send_response(502)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)
            return

        with resp:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Backend-Used", used_backend or "")
            self.send_header("X-Model-Used", used_model or "")
            self.end_headers()
            for line in resp:
                self.wfile.write(line)
                self.wfile.flush()


if __name__ == "__main__":
    httpd = ThreadingHTTPServer((HOST, PORT), ChatHandler)
    print(f"Private Qwen chat running at http://{HOST}:{PORT} (mode={STATE['backend_mode']})", flush=True)
    httpd.serve_forever()
