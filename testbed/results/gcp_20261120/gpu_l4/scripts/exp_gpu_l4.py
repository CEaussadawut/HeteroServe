#!/usr/bin/env python3
"""Experiment F (gcp_20261120): one NVIDIA L4 on the cheapest L4 VM, g2-standard-4 (4 vCPU, 16 GB RAM), Spot, as a
single-GPU baseline for the cloud cost table. Runs on the VM; the startup script has built llama.cpp b23701f7 with CUDA
(sm_89) and fetched the models with their pinned SHA-256 (common_models.py, checked against testbed/models.md).

  1. llama-bench -r 3 (pp512, tg128) on the five models of Experiment A, each at the largest GPU share that loads:
     everything on the GPU when the file fits; otherwise the expert tensors of the first N layers on the CPU (MoE,
     --n-cpu-moe) or the first layers on the CPU (dense, -ngl). The share is searched from most GPU to least.
  2. llama-server, 1/2/4/8 users, exactly the procedure of exp_single_and_concurrency.py (one server per user count,
     -c max(2048, 512 x users), 3 rounds x 64 tokens after a warm-up request) on the three models of experiment #2.

Raw output of every command goes to /data/results/*.log (a crashed run must not look like an empty one)."""
import concurrent.futures, json, os, statistics, subprocess, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_models import ensure_model

BIN = "/opt/heteroserve/llama.cpp/build/bin"
BENCH, SERVER = BIN + "/llama-bench", BIN + "/llama-server"
RES = "/data/results"
OUT = RES + "/exp_gpu_l4.json"
THREADS = 4
PROMPTS = [  # identical to exp_single_and_concurrency.py
    "GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007. Copyright (C) 2007 Free Software Foundation, Inc. Everyone is permitted to copy and distribute verbatim copies of this license document, but changing it is not allowed. Preamble: The GNU General Public License is a free, copyleft license for software and other kinds of works. The licenses for most software and other practical works are designed to take away your freedom to share and change the works. By contrast, the GNU General Public License is intended to guarantee your freedom to share and change all versions of a program. Summarise the text above in three clear sentences.",
    "Explain in plain words why serving a large language model across heterogeneous devices with different memory bandwidths requires careful layer placement, and describe how memory bandwidth limits autoregressive token generation.",
    "Write a concise technical comparison of pipeline parallelism, tensor parallelism, and prefill-decode disaggregation when running quantized 30-billion-parameter language models on a local network.",
    "A research cluster combines an x86 laptop, an Arm Cortex-A76 single-board computer, an older Arm Cortex-A72 board, and a small Maxwell GPU board on a gigabit switch. Outline the key bottlenecks for long-context decoding.",
    "Describe how quantization from 8-bit integers to 6-bit and 4-bit mixed-precision formats reduces memory footprint and memory-bandwidth pressure during LLM decode, and explain why KL divergence can rise faster than perplexity.",
    "Summarize the trade-offs between cloud API inference, dedicated self-hosted cloud virtual machines, and owned local edge hardware for single-user versus multi-user interactive LLM workloads.",
    "Explain what happens to energy per generated token when one slower device in a sequential inference pipeline is power-capped while faster devices remain powered on and idle waiting for activations.",
    "Describe how speculative decoding with a small draft model or an integrated multi-token prediction head changes the arithmetic intensity of transformer verification on bandwidth-limited CPU nodes.",
]
MODELS = ["qwen35_9b_q4km", "qwen3_14b_q4km", "qwen3_30b_q6k", "qwen36_35b_q6k", "qwen3_32b_q6k"]
CONC = ["qwen36_35b_q6k", "qwen3_30b_q6k", "qwen35_9b_q4km"]
CANDS = {  # most GPU first
    "qwen35_9b_q4km": [("ngl", 99)],
    "qwen3_14b_q4km": [("ngl", 99)],
    "qwen3_30b_q6k": [("ncmoe", n) for n in (4, 8, 12, 16, 20, 28, 36)],
    "qwen36_35b_q6k": [("ncmoe", n) for n in (8, 12, 16, 20, 26, 32, 40)],
    "qwen3_32b_q6k": [("ngl", n) for n in (56, 52, 48, 44, 40, 34, 28, 20)],
}


def has_flag(binary, flag):
    r = subprocess.run([binary, "--help"], capture_output=True, text=True)
    return flag in (r.stdout + r.stderr)


NCMOE = {BENCH: has_flag(BENCH, "n-cpu-moe"), SERVER: has_flag(SERVER, "n-cpu-moe")}


def gpu_args(binary, kind, n):
    if kind == "ngl":
        return ["-ngl", str(n)]
    if NCMOE[binary]:
        return ["-ngl", "99", "--n-cpu-moe", str(n)]
    rx = "blk\\.(%s)\\.ffn_(up|down|gate)_exps\\.weight=CPU" % "|".join(str(i) for i in range(n))
    return ["-ngl", "99", "-ot", rx]


def save(out):
    tmp = OUT + ".tmp"
    json.dump(out, open(tmp, "w"), indent=2)
    os.replace(tmp, OUT)


def run_logged(cmd, log):
    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=f, text=True)
        f.write("\n--- stdout ---\n" + r.stdout)
    return r


def wait_health(port, proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def send_one_stream(port, prompt, n_predict=64):  # identical to exp_single_and_concurrency.py
    payload = json.dumps({"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "ignore_eos": True,
                          "cache_prompt": False, "stream": True}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/completion" % port, data=payload,
                                 headers={"Content-Type": "application/json"})
    t_start = time.perf_counter()
    tok_times, timings = [], {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            d = json.loads(line[5:].strip())
            now = time.perf_counter()
            if d.get("content") or d.get("tokens"):
                tok_times.append(now)
            if d.get("stop"):
                timings = d.get("timings", {})
                break
    t_end = time.perf_counter()
    gaps = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    ttft = (tok_times[0] - t_start) * 1000.0 if tok_times else (t_end - t_start) * 1000.0
    return {"n_tok": len(tok_times), "ttft_ms": ttft, "total_s": t_end - t_start, "gaps_ms": gaps, "server_timings": timings}


def serve_np(model_key, path, cfg_list, np_slots, rounds=3, n_predict=64, port=18080):
    """One server for this user count; falls back to a smaller GPU share if it does not start."""
    for kind, n in cfg_list:
        ctx = max(2048, np_slots * 512)
        cmd = [SERVER, "-m", path, "-t", str(THREADS), "-c", str(ctx), "-np", str(np_slots), "--port", str(port),
               "--host", "127.0.0.1", "-cb", "--no-warmup"] + gpu_args(SERVER, kind, n)
        log = "%s/server_%s_np%d_%s%d.log" % (RES, model_key, np_slots, kind, n)
        with open(log, "w") as lf:
            lf.write("$ " + " ".join(cmd) + "\n"); lf.flush()
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            try:
                if not wait_health(port, proc):
                    print("[CONC] %s np=%d %s=%d did not start" % (model_key, np_slots, kind, n), flush=True)
                    continue
                send_one_stream(port, PROMPTS[0], n_predict=8)
                rows = []
                for rd in range(rounds):
                    t0 = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
                        reqs = [f.result() for f in [ex.submit(send_one_stream, port, PROMPTS[(rd + i) % len(PROMPTS)], n_predict)
                                                     for i in range(np_slots)]]
                    wall = time.perf_counter() - t0
                    gaps = [g for r in reqs for g in r["gaps_ms"]]
                    srv_pps = [r["server_timings"].get("predicted_per_second", 0.0) for r in reqs if r["server_timings"]]
                    srv_ms = [r["server_timings"].get("predicted_per_token_ms", 0.0) for r in reqs if r["server_timings"]]
                    rows.append({"round": rd + 1, "wall_s": wall, "total_toks": sum(r["n_tok"] for r in reqs),
                                 "e2e_tok_s": sum(r["n_tok"] for r in reqs) / wall,
                                 "sum_server_decode_tok_s": sum(srv_pps),
                                 "mean_user_tpot_ms": statistics.mean(srv_ms) if srv_ms else None,
                                 "p50_gap_ms": statistics.median(gaps) if gaps else None,
                                 "p95_gap_ms": sorted(gaps)[int(0.95 * (len(gaps) - 1))] if gaps else None,
                                 "ttft_p50_ms": statistics.median(r["ttft_ms"] for r in reqs)})
                res = {"np": np_slots, "threads": THREADS, "gpu_cfg": [kind, n], "rounds": rows,
                       "median_e2e_tok_s": statistics.median(r["e2e_tok_s"] for r in rows),
                       "median_decode_agg_tok_s": statistics.median(r["sum_server_decode_tok_s"] for r in rows),
                       "median_user_tpot_ms": statistics.median(r["mean_user_tpot_ms"] for r in rows),
                       "median_ttft_ms": statistics.median(r["ttft_p50_ms"] for r in rows)}
                print("[CONC] %s np=%d %s=%d: agg decode %.2f tok/s, e2e %.2f, TTFT %.2f s" % (
                    model_key, np_slots, kind, n, res["median_decode_agg_tok_s"], res["median_e2e_tok_s"],
                    res["median_ttft_ms"] / 1000), flush=True)
                return res
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                time.sleep(3)
    return {"np": np_slots, "error": "no GPU share started"}


def main():
    out = {"mode": "g2_standard_4_l4", "hostname": os.uname().nodename, "threads": THREADS,
           "n_cpu_moe_flag": NCMOE[BENCH], "gpu": subprocess.run(
               ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit", "--format=csv,noheader"],
               capture_output=True, text=True).stdout.strip(),
           "models_sha256": {}, "llama_bench": {}, "bench_cfg": {}, "bench_failures": {}, "concurrency": {}}
    paths = {}
    for k in MODELS:
        paths[k], out["models_sha256"][k] = ensure_model(k)
    save(out)
    for k in MODELS:
        for kind, n in CANDS[k]:
            r = run_logged([BENCH, "-m", paths[k], "-t", str(THREADS), "-p", "512", "-n", "128", "-r", "3", "-o", "json"]
                           + gpu_args(BENCH, kind, n), "%s/bench_%s_%s%d.log" % (RES, k, kind, n))
            rows = None
            if r.returncode == 0:
                try:
                    rows = json.loads(r.stdout)
                except ValueError:
                    rows = None
            if rows:
                out["llama_bench"][k], out["bench_cfg"][k] = rows, [kind, n]
                tg = [x for x in rows if x.get("n_gen") == 128]
                print("[BENCH] %s %s=%d tg128 %.2f tok/s" % (k, kind, n, tg[0]["avg_ts"] if tg else -1), flush=True)
                break
            out["bench_failures"].setdefault(k, []).append([kind, n, r.returncode])
            print("[BENCH] %s %s=%d failed (rc %d), trying a smaller GPU share" % (k, kind, n, r.returncode), flush=True)
        save(out)
    for k in CONC:
        if k not in out["bench_cfg"]:
            continue
        start = CANDS[k].index(tuple(out["bench_cfg"][k]))
        out["concurrency"][k] = {}
        for np_slots in (1, 2, 4, 8):
            out["concurrency"][k][str(np_slots)] = serve_np(k, paths[k], CANDS[k][start:], np_slots)
            save(out)
    print("=== DONE exp_gpu_l4 -> %s ===" % OUT, flush=True)


if __name__ == "__main__":
    main()
