#!/usr/bin/env python3
"""Lightweight private-VPC node agent (port 9099) for Wave 2 Pillar J+K.
Runs on every worker VM in the 6-node heterogeneous GCP cluster.
Endpoints:
  GET  /health                     -> node info, primary iface, /proc/net/dev counters
  POST /netem                      -> apply real kernel `tc qdisc replace dev <iface> root netem`
  POST /netem/clear                -> clear tc qdisc (restore native VPC speed)
  POST /rpc/start                  -> start `rpc-server --host 0.0.0.0 --port 50052`
  POST /rpc/stop                   -> stop `rpc-server`
  POST /server/start               -> download model (if needed) & start `llama-server` on port 8080
  POST /server/stop                -> stop `llama-server`
"""
import http.server
import json
import os
import platform
import socketserver
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_models import ensure_model, ensure_hf_file

BIN_DIR = "/opt/heteroserve/llama.cpp/build/bin"
RPC_BIN = f"{BIN_DIR}/rpc-server"
SRV_BIN = f"{BIN_DIR}/llama-server"

EXTRA_JK = {
    "qwen3_32b_q4km": (
        "Qwen/Qwen3-32B-GGUF",
        "938a7432affaec9157f883a87164e2646ae17555",
        "Qwen3-32B-Q4_K_M.gguf",
        "efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689",
    ),
    "qwen3_14b_q4km": (
        "Qwen/Qwen3-14B-GGUF",
        "530227a7d994db8eca5ab5ced2fb692b614357fd",
        "Qwen3-14B-Q4_K_M.gguf",
        "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0",
    ),
    "qwen3_30b_q4km": (
        "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
        "eea7b2be5805a5f151f8847ede8e5f9a9284bf77",
        "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
        "6c997b8af17debdfb01d890214400ccbab00db6acc0ba8da5de1cc906c4774d0",
    ),
}

PROCS = {"rpc": None, "server": None}


def get_primary_iface():
    out = subprocess.check_output(["ip", "route", "show", "default"], text=True)
    for tok_i, tok in enumerate(out.split()):
        if tok == "dev" and tok_i + 1 < len(out.split()):
            return out.split()[tok_i + 1]
    return "ens4"


IFACE = get_primary_iface()


def net_counters(iface=None):
    iface = iface or IFACE
    with open("/proc/net/dev") as f:
        for ln in f:
            if f"{iface}:" in ln:
                parts = ln.split(":", 1)[1].split()
                return {"iface": iface, "rx_bytes": int(parts[0]), "tx_bytes": int(parts[8]), "t": time.time()}
    return {"iface": iface, "rx_bytes": 0, "tx_bytes": 0, "t": time.time()}


def ensure_jk_model(key):
    if key in EXTRA_JK:
        repo, rev, fname, sha = EXTRA_JK[key]
        return ensure_hf_file(repo, rev, fname, f"/data/models/{key}.gguf", expected_sha=sha)
    return ensure_model(key)


def kill_proc(name):
    p = PROCS.get(name)
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)
    PROCS[name] = None
    subprocess.run(["pkill", "-9", "-f", RPC_BIN if name == "rpc" else SRV_BIN], check=False)


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._reply(200, {
                "ok": True,
                "hostname": platform.node(),
                "arch": platform.machine(),
                "cpus": os.cpu_count(),
                "mem_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3), 1),
                "net": net_counters(),
                "rpc_running": PROCS["rpc"] is not None and PROCS["rpc"].poll() is None,
                "server_running": PROCS["server"] is not None and PROCS["server"].poll() is None,
            })
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self):
        clen = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(clen).decode()) if clen > 0 else {}
        try:
            if self.path == "/netem/clear":
                subprocess.run(["tc", "qdisc", "del", "dev", IFACE, "root"], capture_output=True, check=False)
                self._reply(200, {"ok": True, "iface": IFACE, "net": net_counters()})
            elif self.path == "/netem":
                rate = body.get("rate")       # e.g. "100mbit" or None
                delay_ms = body.get("delay_ms", 0)  # one-way delay in ms (0 = none)
                subprocess.run(["tc", "qdisc", "del", "dev", IFACE, "root"], capture_output=True, check=False)
                cmd = ["tc", "qdisc", "replace", "dev", IFACE, "root", "netem"]
                if delay_ms and float(delay_ms) > 0:
                    cmd += ["delay", f"{delay_ms}ms"]
                if rate:
                    cmd += ["rate", str(rate)]
                if len(cmd) > 7:
                    r = subprocess.run(cmd, capture_output=True, text=True)
                    if r.returncode != 0:
                        self._reply(500, {"ok": False, "cmd": cmd, "err": r.stderr})
                        return
                qshow = subprocess.check_output(["tc", "qdisc", "show", "dev", IFACE], text=True).strip()
                self._reply(200, {"ok": True, "iface": IFACE, "qdisc": qshow, "net": net_counters()})
            elif self.path == "/rpc/start":
                kill_proc("rpc")
                port = int(body.get("port", 50052))
                threads = int(body.get("threads", max(1, (os.cpu_count() or 4) // 2)))
                cmd = [RPC_BIN, "-H", "0.0.0.0", "-p", str(port), "-t", str(threads)]
                logf = open("/data/results/rpc_server.log", "w")
                PROCS["rpc"] = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
                time.sleep(1.5)
                self._reply(200, {"ok": PROCS["rpc"].poll() is None, "pid": PROCS["rpc"].pid, "cmd": cmd})
            elif self.path == "/rpc/stop":
                kill_proc("rpc")
                self._reply(200, {"ok": True})
            elif self.path == "/server/start":
                kill_proc("server")
                mk = body["model"]
                mpath, _ = ensure_jk_model(mk)
                port = int(body.get("port", 8080))
                threads = int(body.get("threads", max(1, (os.cpu_count() or 4) // 2)))
                np_val = int(body.get("np", 4))
                ctx = int(body.get("ctx", 8192))
                extra = body.get("extra_args", [])
                cmd = [SRV_BIN, "-m", mpath, "--host", "0.0.0.0", "--port", str(port),
                       "-t", str(threads), "-np", str(np_val), "-c", str(ctx), "-fa", "on", "--metrics"] + extra
                logf = open("/data/results/llama_server.log", "w")
                PROCS["server"] = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
                # Wait up to 180s for /health
                ok = False
                for _ in range(180):
                    if PROCS["server"].poll() is not None:
                        break
                    try:
                        r = subprocess.run(["curl", "-sf", f"http://127.0.0.1:{port}/health"], capture_output=True, timeout=2)
                        if r.returncode == 0:
                            ok = True
                            break
                    except Exception:
                        pass
                    time.sleep(1)
                self._reply(200 if ok else 500, {"ok": ok, "cmd": cmd})
            elif self.path == "/server/stop":
                kill_proc("server")
                self._reply(200, {"ok": True})
            else:
                self._reply(404, {"error": "unknown endpoint"})
        except Exception as e:
            self._reply(500, {"ok": False, "error": str(e)})


class ThreadedTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9099
    print(f"[netem_agent] Listening on 0.0.0.0:{port} iface={IFACE}", flush=True)
    ThreadedTCPServer(("0.0.0.0", port), Handler).serve_forever()
