#!/usr/bin/env python3
"""Wave 2 Pillar F2: Multi-Generation NVIDIA Cloud GPU Comparison (T4 16GB GDDR6 Turing & V100 16GB HBM2 Volta)
Apples-to-apples with hs-gpu-l4 (L4 24GB GDDR6 Ada).
Measures:
  1. Single-user llama-bench (-r 3) across 16GB VRAM-resident models AND 16GB VRAM-overflow models
     (proving HeteroServe MoE expert-level hybrid offload -ncmoe beats naive layer-split -ngl on 16GB GPUs!)
  2. KV-depth sweep (0..16384) on GPU FlashAttention across Turing sm_75 vs Volta sm_70 vs Ada sm_89
  3. Live llama-server concurrency (-np 1, 2, 4, 8, 16) with 200ms NVML DC GPU board power (W, J/tok, VRAM, temp)
  NOTE: NVML GPU power is DC GPU board power only (excludes CPU/DRAM/PSU/cooling) and is NEVER mixed
  with Shelly AC wall-metered power from the 4-device edge cluster.
"""
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_models import ensure_hf_file
from exp_gpu_l4 import (
    BENCH, SERVER, RES_DIR, GpuPowerSampler, get_model, run_bench, run_concurrency_gpu
)

EXTRA_F2 = {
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
}


def get_f2_model(key):
    if key in EXTRA_F2:
        repo, rev, fname, sha = EXTRA_F2[key]
        return ensure_hf_file(repo, rev, fname, f"/data/models/{key}.gguf", expected_sha=sha)
    return get_model(key)


def gcs_sync(vm_tag):
    subprocess.run(
        f"gcloud storage cp {RES_DIR}/*.json {RES_DIR}/*.log gs://heteroserve-gcp-20261120-hpc/results/{vm_tag}/ 2>/dev/null || true",
        shell=True, check=False
    )


def main():
    vm_tag = sys.argv[1]  # e.g. hs-gpu-t4 or hs-gpu-v100
    cpu_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    out_path = f"{RES_DIR}/exp_f2_{vm_tag}.json"

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit,clocks.max.mem,clocks.max.sm",
         "--format=csv,noheader"], text=True
    ).strip()
    sampler = GpuPowerSampler()
    sampler.start()
    time.sleep(5)
    idle_pwr = sampler.stop()
    print(f"[{vm_tag}] {gpu_info} | idle={idle_pwr.get('mean_gpu_w')}W", flush=True)

    out = {
        "vm_tag": vm_tag,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpu_info": gpu_info,
        "cpu_threads": cpu_threads,
        "power_measurement_note": "NVML DC GPU board power only (excludes host CPU/DRAM/PSU); NOT comparable directly to Shelly AC wall-plug power.",
        "idle_gpu_power": idle_pwr,
        "single_user_bench": [],
        "kv_depth_sweep": [],
        "concurrency_server": [],
    }
    json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync(vm_tag)

    # 1. Single-user VRAM-resident & 16GB VRAM-overflow hybrid sweeps (-r 3)
    bench_plan = [
        # Full VRAM fits cleanly in 16GB (direct T4 vs L4 vs V100 HBM2 comparison)
        ("tinyllama_q4_0", 99, 0, "vram_full"),
        ("tinyllama_q4km", 99, 0, "vram_full"),
        ("tinyllama_q6k",  99, 0, "vram_full"),
        ("tinyllama_q8_0", 99, 0, "vram_full"),
        ("qwen35_9b_q4km", 99, 0, "vram_full"),
        ("qwen3_14b_q4km", 99, 0, "vram_full"),
        # 16GB VRAM overflow: Qwen3-30B-A3B Q4_K_M (18.6 GB) — MoE expert offload vs naive layer-split
        ("qwen3_30b_q4km", 99, 10, "hybrid_moe_ncmoe10"),
        ("qwen3_30b_q4km", 99, 14, "hybrid_moe_ncmoe14"),
        ("qwen3_30b_q4km", 99, 18, "hybrid_moe_ncmoe18"),
        ("qwen3_30b_q4km", 32, 0,  "hybrid_ngl32"),
        ("qwen3_30b_q4km", 28, 0,  "hybrid_ngl28"),
        # 16GB VRAM overflow: Qwen3.6-35B-A3B Q4_K_M (22.3 GB) — MoE expert offload vs naive layer-split
        ("qwen36_35b_q4km", 99, 16, "hybrid_moe_ncmoe16"),
        ("qwen36_35b_q4km", 99, 20, "hybrid_moe_ncmoe20"),
        ("qwen36_35b_q4km", 99, 24, "hybrid_moe_ncmoe24"),
        ("qwen36_35b_q4km", 22, 0,  "hybrid_ngl22"),
        # 16GB VRAM overflow: Qwen3-32B dense Q4_K_M (19.8 GB) — naive layer split (no MoE experts)
        ("qwen3_32b_q4km", 42, 0, "hybrid_dense_ngl42"),
        ("qwen3_32b_q4km", 36, 0, "hybrid_dense_ngl36"),
    ]

    model_paths = {}
    for mk, ngl, ncmoe, mode in bench_plan:
        if mk not in model_paths:
            model_paths[mk], _ = get_f2_model(mk)
        print(f"[BENCH] {mk} mode={mode} ngl={ngl} ncmoe={ncmoe}", flush=True)
        sampler = GpuPowerSampler()
        sampler.start()
        bres = run_bench(model_paths[mk], ngl=ngl, ncmoe=ncmoe, threads=cpu_threads, p=512, n=128, d=0, fa=1, reps=3)
        pwr = sampler.stop()
        if bres.get("rc") == 0 and bres.get("rows"):
            rows = bres["rows"]
            pp = [r["avg_ts"] for r in rows if r["n_prompt"] == 512 and r["n_gen"] == 0]
            tg = [r["avg_ts"] for r in rows if r["n_gen"] == 128 and r["n_prompt"] == 0]
            pp_v = pp[0] if pp else None
            tg_v = tg[0] if tg else None
            print(f"  -> pp512={pp_v}  tg128={tg_v}  meanW={pwr.get('mean_gpu_w')}  maxVRAM={pwr.get('max_vram_mib')}", flush=True)
            out["single_user_bench"].append({
                "model": mk, "mode": mode, "ngl": ngl, "ncmoe": ncmoe,
                "pp512_tps": pp_v, "tg128_tps": tg_v, "gpu_power": pwr, "raw_rows": rows
            })
        else:
            err = bres.get("error", str(bres))
            print(f"  -> FAILED: {err}", flush=True)
            out["single_user_bench"].append({
                "model": mk, "mode": mode, "ngl": ngl, "ncmoe": ncmoe, "error": err
            })
        json.dump(out, open(out_path, "w"), indent=2)
        gcs_sync(vm_tag)

    # 2. KV-depth sweep (0..16384) on VRAM-resident models
    for mk in ("qwen35_9b_q4km", "qwen3_14b_q4km"):
        for d in (0, 512, 2048, 4096, 8192, 16384):
            bres = run_bench(model_paths[mk], ngl=99, ncmoe=0, threads=cpu_threads, p=0, n=64, d=d, fa=1, reps=3)
            rows = bres.get("rows") if bres.get("rc") == 0 else None
            err = None if rows else bres.get("error", str(bres))
            tg = [r["avg_ts"] for r in rows if r["n_gen"] == 64] if rows else []
            tg_v = tg[0] if tg else None
            print(f"[KV] {mk} d={d:5d} -> tg64={tg_v} (err={err if not rows else 'ok'})", flush=True)
            out["kv_depth_sweep"].append({"model": mk, "d": d, "tg64_tps": tg_v, "error": err})
        json.dump(out, open(out_path, "w"), indent=2)
        gcs_sync(vm_tag)

    # 3. Live llama-server multi-user concurrency (-np 1, 2, 4, 8, 16) + 200ms NVML power
    # Pick best working ncmoe for qwen3_30b_q4km from Stage 1
    best_30b_ncmoe = 14
    valid_30b = [x for x in out["single_user_bench"] if x.get("model") == "qwen3_30b_q4km" and x.get("ncmoe", 0) > 0 and x.get("tg128_tps")]
    if valid_30b:
        best_30b_ncmoe = max(valid_30b, key=lambda x: x["tg128_tps"])["ncmoe"]

    conc_plan = [
        ("qwen35_9b_q4km_vram", "qwen35_9b_q4km", 99, 0, [1, 2, 4, 8, 16]),
        ("qwen3_14b_q4km_vram", "qwen3_14b_q4km", 99, 0, [1, 2, 4, 8, 16]),
        ("qwen3_30b_q4km_hybrid", "qwen3_30b_q4km", 99, best_30b_ncmoe, [1, 2, 4, 8]),
    ]
    out["concurrency_server"] = {}
    for tag, mk, ngl, ncmoe, nps in conc_plan:
        print(f"[CONC] {tag} ({mk}) ngl={ngl} ncmoe={ncmoe} nps={nps} ...", flush=True)
        try:
            res = run_concurrency_gpu(tag, model_paths[mk], nps, ngl=ngl, ncmoe=ncmoe, threads=cpu_threads, ctx_per_slot=512, n_gen=128)
            out["concurrency_server"][tag] = res
        except Exception as e:
            print(f"  -> CONC ERR: {e}", flush=True)
            out["concurrency_server"][tag] = {"error": str(e)}
        json.dump(out, open(out_path, "w"), indent=2)
        gcs_sync(vm_tag)

    print(f"=== PILLAR F2 ({vm_tag}) COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
