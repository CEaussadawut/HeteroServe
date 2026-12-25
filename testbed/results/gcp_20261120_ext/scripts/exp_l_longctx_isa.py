#!/usr/bin/env python3
"""Wave 1 Pillar L: Extended Long-Context (up to 32K KV) fa_bench_cpu + Multi-Thread Scaling (t=1,2,4,8,16)
on t2d-standard-16 (AMD EPYC Milan 16 full physical cores, 64GB RAM). Auto-syncs to GCS."""
import json
import os
import platform
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_models import ensure_model

LLAMA_DIR = "/opt/heteroserve/llama.cpp"
BENCH = f"{LLAMA_DIR}/build/bin/llama-bench"
RES_DIR = "/data/results"


def gcs_sync(tag):
    subprocess.run(f"gcloud storage cp {RES_DIR}/*.json {RES_DIR}/*.txt gs://heteroserve-gcp-20261120-hpc/results/{tag}/ 2>/dev/null || true",
                   shell=True, check=False)


def main():
    vm_tag = sys.argv[1]
    fa_src = sys.argv[2]
    max_t = int(sys.argv[3])
    out_path = f"{RES_DIR}/exp_l_isa_{vm_tag}.json"
    out = {
        "vm_tag": vm_tag, "hostname": platform.node(), "arch": platform.machine(),
        "lscpu": subprocess.check_output(["lscpu"], text=True),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "thread_scaling": {}, "all9_bench": {}, "fa_bench_32k": {},
    }

    # 1. Compile fa_bench_cpu and sweep up to n_kv = 32768 across all 9 shapes (2 passes)
    fa_bin = f"{RES_DIR}/fa_bench_cpu"
    subprocess.run([
        "g++", "-O2", "-std=c++17", fa_src,
        "-I", f"{LLAMA_DIR}/ggml/include", "-L", f"{LLAMA_DIR}/build/bin",
        "-lggml", "-lggml-base", "-lggml-cpu", f"-Wl,-rpath,{LLAMA_DIR}/build/bin", "-o", fa_bin
    ], check=True)

    import re
    SHAPES = {
        "64x32x4": 22, "128x16x8": 28, "128x32x8": 36, "128x40x8": 40,
        "128x32x4": 28, "128x64x8": 64, "256x16x4": 8, "256x24x4": 12, "256x16x2": 10,
    }
    depths = [256, 512, 1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768]
    pts = {}
    order = list(SHAPES)
    for p_idx, sh_list in ((1, order), (2, order[::-1])):
        for sh in sh_list:
            hd, nh, nkv = sh.split("x")
            r = subprocess.run([fa_bin, hd, nh, nkv, str(SHAPES[sh]), "15", str(max_t), ",".join(map(str, depths))],
                               capture_output=True, text=True, check=True)
            for ln in (r.stdout + r.stderr).splitlines():
                m = re.search(r"n_kv (\d+) us_per_graph [\d.]+ us_per_op ([\d.]+)", ln)
                if m:
                    pts.setdefault(sh, {}).setdefault(int(m.group(1)), {})[p_idx] = float(m.group(2))
            print(f"[FA-32K] pass={p_idx} shape={sh} done", flush=True)
    for sh, by_d in pts.items():
        out["fa_bench_32k"][sh] = {str(d): round((v[1] + v[2]) / 2.0, 3) for d, v in sorted(by_d.items()) if 1 in v and 2 in v}
    json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync(vm_tag)

    # 2. All 9 models at max_t (-r 3)
    models = ["tinyllama_q3km", "tinyllama_q4_0", "tinyllama_q4km", "tinyllama_q6k", "tinyllama_q8_0",
              "qwen35_9b_q4km", "qwen3_30b_q6k", "qwen36_35b_q6k", "qwen3_32b_q6k"]
    paths = {}
    for mk in models:
        paths[mk], _ = ensure_model(mk)
        r = subprocess.check_output([BENCH, "-m", paths[mk], "-t", str(max_t), "-p", "512", "-n", "128", "-r", "3", "-o", "json"], text=True)
        rows = json.loads(r)
        out["all9_bench"][mk] = rows
        tg = [x["avg_ts"] for x in rows if x["n_gen"] == 128 and x["n_prompt"] == 0]
        pp = [x["avg_ts"] for x in rows if x["n_prompt"] == 512 and x["n_gen"] == 0]
        print(f"[BENCH-T{max_t}] {mk:18s}: pp512={pp[0]:7.2f}  tg128={tg[0]:7.2f}", flush=True)
        json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync(vm_tag)

    # 3. Thread scaling sweep (t = 1, 2, 4, 8, max_t) on 4 flagship models
    t_list = sorted(set([1, 2, 4, 8, max_t]))
    for mk in ("qwen35_9b_q4km", "qwen3_30b_q6k", "qwen36_35b_q6k", "qwen3_32b_q6k"):
        out["thread_scaling"][mk] = {}
        for t in t_list:
            r = subprocess.check_output([BENCH, "-m", paths[mk], "-t", str(t), "-p", "256", "-n", "64", "-r", "3", "-o", "json"], text=True)
            rows = json.loads(r)
            out["thread_scaling"][mk][str(t)] = rows
            tg = [x["avg_ts"] for x in rows if x["n_gen"] == 64 and x["n_prompt"] == 0]
            print(f"[THREAD-SCALE] {mk:18s} t={t:2d}: tg64={tg[0]:6.2f}", flush=True)
        json.dump(out, open(out_path, "w"), indent=2)
        gcs_sync(vm_tag)

    print(f"=== PILLAR L ({vm_tag}) DONE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
