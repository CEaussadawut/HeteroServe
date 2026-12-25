#!/usr/bin/env python3
"""Experiment F: Cloud NVIDIA L4 (24 GB GDDR6) Baseline on GCP g2-standard-16 (asia-southeast1).
Measures:
  1. Single-user llama-bench (-r 3) across VRAM-resident and VRAM-overflow (GPU+CPU hybrid) models
  2. KV-depth sweep (-d 0..8192) on L4 CUDA
  3. Live multi-user concurrency (llama-server -np 1, 2, 4, 8[, 16]) with NVML GPU board power telemetry (nvidia-smi)
  4. Exact Singapore GCP pricing (THB / 1M output tokens, On-Demand & Spot)

NOTE: NVML GPU power is DC GPU board power only (excludes CPU/DRAM/PSU/cooling) and is NEVER mixed
with Shelly AC wall-metered power from the 4-device edge cluster."""
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_models import MODELS, ensure_model, ensure_hf_file

BENCH = "/opt/heteroserve/llama.cpp/build/bin/llama-bench"
SERVER = "/opt/heteroserve/llama.cpp/build/bin/llama-server"
RES_DIR = "/data/results"

# Extra Q4_K_M / Q5_K_M models that fit inside or near 24 GB L4 VRAM (pinned revs & exact HF LFS SHA-256)
EXTRA_MODELS = {
    "qwen3_30b_q4km": (
        "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
        "eea7b2be5805a5f151f8847ede8e5f9a9284bf77",
        "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
        "6c997b8af17debdfb01d890214400ccbab00db6acc0ba8da5de1cc906c4774d0",
    ),
    "qwen36_35b_q4km": (
        "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF",
        "5c2410d71524f4f72b023ce8daf7a80528226d5f",
        "Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf",
        "b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772",
    ),
    "qwen36_35b_q5km": (
        "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF",
        "5c2410d71524f4f72b023ce8daf7a80528226d5f",
        "Qwen_Qwen3.6-35B-A3B-Q5_K_M.gguf",
        "ec438d1326eb11d8bb94785c54739cd4b60b01ae32bd8532e232a046b19d296d",
    ),
}

PROMPTS = [
    "GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007. Copyright (C) 2007 Free Software Foundation, Inc. Everyone is permitted to copy and distribute verbatim copies of this license document, but changing it is not allowed. Preamble: The GNU General Public License is a free, copyleft license for software and other kinds of works. The licenses for most software and other practical works are designed to take away your freedom to share and change the works. By contrast, the GNU General Public License is intended to guarantee your freedom to share and change all versions of a program. Summarise the text above in three clear sentences.",
    "Explain in plain words why serving a large language model across heterogeneous devices with different memory bandwidths requires careful layer placement, and describe how memory bandwidth limits autoregressive token generation.",
    "Write a concise technical comparison of pipeline parallelism, tensor parallelism, and prefill-decode disaggregation when running quantized 30-billion-parameter language models on a local network.",
    "A research cluster combines an x86 laptop, an Arm Cortex-A76 single-board computer, an older Arm Cortex-A72 board, and a small Maxwell GPU board on a gigabit switch. Outline the key bottlenecks for long-context decoding.",
    "Describe how mixture-of-experts layers change the memory-bandwidth and multi-user batching characteristics of autoregressive decoding compared with dense transformers.",
    "Outline three practical engineering challenges when streaming key-value cache state between two servers over a local Ethernet link during prefill-decode disaggregation.",
    "Why does DVFS frequency scaling save energy on datacenter GPUs during memory-bound decoding yet increase cluster energy per token on sequential single-board-computer pipelines?",
    "Summarise the trade-offs between Q8_0, Q6_K, Q5_K_M, and Q4_K_M weight quantisation when evaluating Kullback-Leibler divergence against full-precision reference logits.",
]


class GpuPowerSampler:
    """Polls nvidia-smi DC GPU board power, clocks, temp, and VRAM every 200 ms."""
    def __init__(self):
        self.samples = []
        self._stop = threading.Event()
        self._th = None

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw,memory.used,temperature.gpu,utilization.gpu",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=2
                ).strip()
                parts = [float(x.strip()) for x in out.split(",")]
                self.samples.append({"t": time.perf_counter(), "w": parts[0], "vram_mib": parts[1], "temp_c": parts[2], "util_pct": parts[3]})
            except Exception:
                pass
            time.sleep(0.2)

    def start(self):
        self.samples = []
        self._stop.clear()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=2)
        if not self.samples:
            return {}
        ws = [s["w"] for s in self.samples]
        return {
            "n_samples": len(ws),
            "mean_gpu_w": round(statistics.mean(ws), 2),
            "max_gpu_w": round(max(ws), 2),
            "max_vram_mib": round(max(s["vram_mib"] for s in self.samples), 1),
            "max_temp_c": round(max(s["temp_c"] for s in self.samples), 1),
            "mean_util_pct": round(statistics.mean(s["util_pct"] for s in self.samples), 1),
        }


def get_model(key):
    if key in MODELS:
        return ensure_model(key)
    repo, rev, fname, sha = EXTRA_MODELS[key]
    dst = f"/data/models/{key}.gguf"
    return ensure_hf_file(repo, rev, fname, dst, expected_sha=sha)


def run_bench(model_path, ngl=99, ncmoe=0, threads=8, p=512, n=128, d=0, fa=1, reps=3):
    cmd = [BENCH, "-m", model_path, "-t", str(threads), "-ngl", str(ngl),
           "-fa", str(fa), "-p", str(p), "-n", str(n), "-d", str(d), "-r", str(reps), "-o", "json"]
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip().startswith("["):
        return {"rc": r.returncode, "error": r.stderr[-400:]}
    return {"rc": 0, "rows": json.loads(r.stdout)}


def wait_health(port, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Server :{port} not healthy")


def http_post(port, path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def run_concurrency_gpu(tag, model_path, np_list, ngl=99, ncmoe=0, threads=8, ctx_per_slot=512, n_gen=64, port=18200):
    res = {}
    for np_ in np_list:
        ctx = max(2048, np_ * ctx_per_slot)
        cmd = [SERVER, "-m", model_path, "-t", str(threads), "-ngl", str(ngl),
               "-c", str(ctx), "-np", str(np_), "-fa", "on", "-cb", "--no-warmup",
               "--host", "127.0.0.1", "--port", str(port)]
        if ncmoe > 0:
            cmd += ["--n-cpu-moe", str(ncmoe)]
        logp = f"{RES_DIR}/gpu_srv_{tag}_np{np_}.log"
        logf = open(logp, "w")
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        try:
            wait_health(port, timeout=240)
            # Warmup
            http_post(port, "/completion", {"prompt": PROMPTS[0], "n_predict": 8, "temperature": 0.0, "top_k": 1, "ignore_eos": True, "cache_prompt": False})
            rounds = []
            for rd in range(3):
                sampler = GpuPowerSampler()
                sampler.start()
                t0 = time.perf_counter()
                def one_u(idx):
                    r = http_post(port, "/completion", {
                        "prompt": PROMPTS[(rd + idx) % len(PROMPTS)],
                        "n_predict": n_gen, "temperature": 0.0, "top_k": 1,
                        "ignore_eos": True, "cache_prompt": False
                    })
                    return r.get("timings", {})
                with concurrent.futures.ThreadPoolExecutor(max_workers=np_) as ex:
                    tms = list(ex.map(one_u, range(np_)))
                wall_s = time.perf_counter() - t0
                pwr = sampler.stop()
                pred_ms_list = [t.get("predicted_per_token_ms") for t in tms if t.get("predicted_per_token_ms")]
                ttft_ms_list = [t.get("prompt_ms") for t in tms if t.get("prompt_ms")]
                agg_dec = sum(1000.0 / x for x in pred_ms_list) if pred_ms_list else 0.0
                e2e = (np_ * n_gen) / wall_s
                gpu_j_per_tok = (pwr.get("mean_gpu_w", 0.0) * wall_s) / (np_ * n_gen) if pwr else None
                rounds.append({
                    "round": rd + 1, "wall_s": round(wall_s, 3),
                    "agg_decode_tok_s": round(agg_dec, 2),
                    "e2e_tok_s": round(e2e, 2),
                    "mean_user_tpot_ms": round(statistics.mean(pred_ms_list), 2) if pred_ms_list else None,
                    "mean_ttft_ms": round(statistics.mean(ttft_ms_list), 1) if ttft_ms_list else None,
                    "nvml_gpu_j_per_tok": round(gpu_j_per_tok, 3) if gpu_j_per_tok else None,
                    "nvml": pwr,
                })
            entry = {
                "np": np_, "ngl": ngl, "ncmoe": ncmoe, "ctx": ctx,
                "median_decode_agg_tok_s": round(statistics.median(r["agg_decode_tok_s"] for r in rounds), 2),
                "median_e2e_tok_s": round(statistics.median(r["e2e_tok_s"] for r in rounds), 2),
                "median_user_tpot_ms": round(statistics.median(r["mean_user_tpot_ms"] for r in rounds), 2),
                "median_ttft_ms": round(statistics.median(r["mean_ttft_ms"] for r in rounds), 1),
                "median_nvml_gpu_w": round(statistics.median(r["nvml"]["mean_gpu_w"] for r in rounds), 2),
                "median_nvml_gpu_j_per_tok": round(statistics.median(r["nvml_gpu_j_per_tok"] for r in rounds), 3),
                "max_vram_mib": max(r["nvml"]["max_vram_mib"] for r in rounds),
                "rounds": rounds,
            }
            res[str(np_)] = entry
            print(f"[GPU-CONC] {tag} np={np_}: agg_dec={entry['median_decode_agg_tok_s']} e2e={entry['median_e2e_tok_s']} tpot={entry['median_user_tpot_ms']}ms ttft={entry['median_ttft_ms']/1000:.2f}s gpu_W={entry['median_nvml_gpu_w']}W gpu_J/tok={entry['median_nvml_gpu_j_per_tok']} vram={entry['max_vram_mib']}MiB", flush=True)
        except Exception as e:
            tail = ""
            try:
                logf.flush()
                tail = open(logp).read()[-400:]
            except Exception:
                pass
            res[str(np_)] = {"error": str(e), "log_tail": tail}
            print(f"[GPU-CONC] {tag} np={np_}: ERROR {e}", flush=True)
        finally:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill()
            logf.close()
    return res


def main():
    out_path = f"{RES_DIR}/exp_gpu_l4.json"
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit,power.default_limit", "--format=csv,noheader"],
        text=True
    ).strip()
    idle_w = float(subprocess.check_output(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True).strip())
    out = {
        "gpu_info": gpu_info,
        "idle_nvml_gpu_w": idle_w,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "models_sha256": {},
        "llama_bench": {},
        "depth_sweep": {},
        "concurrency": {},
    }
    print(f"[GPU] {gpu_info} | idle={idle_w}W", flush=True)

    # Download & verify models
    model_keys = [
        "tinyllama_q4_0", "tinyllama_q4km", "tinyllama_q6k", "tinyllama_q8_0",
        "qwen35_9b_q4km", "qwen3_14b_q4km",
        "qwen3_30b_q4km", "qwen3_30b_q6k",
        "qwen36_35b_q4km", "qwen36_35b_q5km", "qwen36_35b_q6k",
        "qwen3_32b_q6k",
    ]
    paths = {}
    for mk in model_keys:
        p, sha = get_model(mk)
        paths[mk] = p
        out["models_sha256"][mk] = {"sha256": sha, "size_bytes": os.path.getsize(p)}
        json.dump(out, open(out_path, "w"), indent=2)

    # 1. Single-user llama-bench (-r 3)
    bench_plan = [
        ("tinyllama_q4_0_ngl99",  "tinyllama_q4_0",  99, 0),
        ("tinyllama_q4km_ngl99",  "tinyllama_q4km",  99, 0),
        ("tinyllama_q6k_ngl99",   "tinyllama_q6k",   99, 0),
        ("tinyllama_q8_0_ngl99",  "tinyllama_q8_0",  99, 0),
        ("qwen35_9b_q4km_ngl99",  "qwen35_9b_q4km",  99, 0),
        ("qwen3_14b_q4km_ngl99",  "qwen3_14b_q4km",  99, 0),
        ("qwen3_30b_q4km_ngl99",  "qwen3_30b_q4km",  99, 0),
        ("qwen36_35b_q4km_ngl99", "qwen36_35b_q4km", 99, 0),
        # VRAM-overflow hybrid GPU+CPU on >24 GB flagship models!
        ("qwen3_30b_q6k_ncmoe12",  "qwen3_30b_q6k",  99, 12),
        ("qwen3_30b_q6k_ncmoe8",   "qwen3_30b_q6k",  99, 8),
        ("qwen3_30b_q6k_ngl40",    "qwen3_30b_q6k",  40, 0),
        ("qwen36_35b_q5km_ncmoe10","qwen36_35b_q5km",99, 10),
        ("qwen36_35b_q5km_ncmoe14","qwen36_35b_q5km",99, 14),
        ("qwen36_35b_q6k_ncmoe18", "qwen36_35b_q6k", 99, 18),
        ("qwen36_35b_q6k_ncmoe22", "qwen36_35b_q6k", 99, 22),
        ("qwen36_35b_q6k_ngl26",   "qwen36_35b_q6k", 26, 0),
        ("qwen3_32b_q6k_ngl48",    "qwen3_32b_q6k",  48, 0),
        ("qwen3_32b_q6k_ngl44",    "qwen3_32b_q6k",  44, 0),
    ]
    for tag, mk, ngl, ncmoe in bench_plan:
        b = run_bench(paths[mk], ngl=ngl, ncmoe=ncmoe, threads=8, reps=3)
        out["llama_bench"][tag] = b
        if b["rc"] == 0:
            pp = [r["avg_ts"] for r in b["rows"] if r["n_prompt"] == 512 and r["n_gen"] == 0]
            tg = [r["avg_ts"] for r in b["rows"] if r["n_gen"] == 128 and r["n_prompt"] == 0]
            print(f"[GPU-BENCH] {tag:26s}: pp512={pp[0] if pp else 0:7.1f}  tg128={tg[0] if tg else 0:6.2f}", flush=True)
        else:
            print(f"[GPU-BENCH] {tag:26s}: FAIL rc={b['rc']} {b.get('error','')[:120]}", flush=True)
        json.dump(out, open(out_path, "w"), indent=2)

    # 2. KV-depth sweep on L4 CUDA (Qwen3.5-9B Q4_K_M & Qwen3-30B-A3B Q4_K_M, d=0,512,2048,4096,8192)
    for mk in ("qwen35_9b_q4km", "qwen3_30b_q4km"):
        out["depth_sweep"][mk] = {}
        for d in (0, 512, 2048, 4096, 8192):
            b = run_bench(paths[mk], ngl=99, ncmoe=0, threads=8, p=0, n=64, d=d, reps=3)
            out["depth_sweep"][mk][str(d)] = b
            tg = [r["avg_ts"] for r in (b.get("rows") or []) if r["n_gen"] == 64]
            print(f"[GPU-DEPTH] {mk} d={d:4d}: tg64={tg}", flush=True)
        json.dump(out, open(out_path, "w"), indent=2)

    # 3. Live Multi-User Concurrency + NVML GPU Power
    # Pick best working ncmoe/ngl for each overflow model
    def best_ncmoe(cands):
        best_c, best_tg = None, -1.0
        for tag, ngl, ncmoe in cands:
            b = out["llama_bench"].get(tag, {})
            if b.get("rc") == 0:
                tgs = [r["avg_ts"] for r in b["rows"] if r["n_gen"] == 128 and r["n_prompt"] == 0]
                if tgs and tgs[0] > best_tg:
                    best_tg, best_c = tgs[0], (ngl, ncmoe)
        return best_c

    conc_plan = [
        ("qwen35_9b_q4km_vram",  "qwen35_9b_q4km",  [1, 2, 4, 8, 16], 99, 0),
        ("qwen3_30b_q4km_vram",  "qwen3_30b_q4km",  [1, 2, 4, 8],     99, 0),
        ("qwen36_35b_q4km_vram", "qwen36_35b_q4km", [1, 2, 4, 8],     99, 0),
    ]
    c30 = best_ncmoe([("qwen3_30b_q6k_ncmoe8", 99, 8), ("qwen3_30b_q6k_ncmoe12", 99, 12), ("qwen3_30b_q6k_ngl40", 40, 0)])
    if c30:
        conc_plan.append(("qwen3_30b_q6k_hybrid", "qwen3_30b_q6k", [1, 2, 4, 8], c30[0], c30[1]))
    c35_5 = best_ncmoe([("qwen36_35b_q5km_ncmoe10", 99, 10), ("qwen36_35b_q5km_ncmoe14", 99, 14)])
    if c35_5:
        conc_plan.append(("qwen36_35b_q5km_hybrid", "qwen36_35b_q5km", [1, 2, 4, 8], c35_5[0], c35_5[1]))
    c35_6 = best_ncmoe([("qwen36_35b_q6k_ncmoe18", 99, 18), ("qwen36_35b_q6k_ncmoe22", 99, 22), ("qwen36_35b_q6k_ngl26", 26, 0)])
    if c35_6:
        conc_plan.append(("qwen36_35b_q6k_hybrid", "qwen36_35b_q6k", [1, 2, 4, 8], c35_6[0], c35_6[1]))
    c32 = best_ncmoe([("qwen3_32b_q6k_ngl48", 48, 0), ("qwen3_32b_q6k_ngl44", 44, 0)])
    if c32:
        conc_plan.append(("qwen3_32b_q6k_hybrid", "qwen3_32b_q6k", [1, 2, 4], c32[0], c32[1]))

    for tag, mk, nps, ngl, ncmoe in conc_plan:
        out["concurrency"][tag] = run_concurrency_gpu(tag, paths[mk], nps, ngl=ngl, ncmoe=ncmoe, threads=8)
        json.dump(out, open(out_path, "w"), indent=2)

    print(f"=== EXPERIMENT F (L4 GPU) DONE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
