#!/usr/bin/env python3
"""Wave 2 Pillar I-235B: Dedicated Frontier 235B-A22B MoE Benchmark + 2D SpecDec on c4a-highmem-64
(64 physical Google Axion Arm64 Neoverse-V2 cores, 512 GB DDR5 RAM).
Measures:
  1. Qwen3-235B-A22B-Instruct-2507 across IQ4_XS (125.5 GB), Q4_K_M (142.2 GB), and Q6_K (193.0 GB)
     - llama-bench -r 3 thread scaling (t = 8, 16, 32, 64) on Q4_K_M + t=64 on IQ4_XS & Q6_K
     - KV depth scaling (d = 0, 512, 2048, 4096, 8192) on Q4_K_M
     - Directly validates HeteroServe Eq. 1 (bandwidth roof on 22B active params vs 235B total!)
  2. Speculative decoding on Qwen3-235B-A22B Q4_K_M (9 prompts: 3 code + 3 math + 3 prose, n=64)
     x Drafts {Qwen3-0.6B Q8_0, Qwen3-1.7B Q8_0, Qwen3-4B Q4_K_M} x k in {4, 8, 16}.
Auto-syncs every checkpoint to gs://heteroserve-gcp-20261120-hpc/results/hs-frontier-235b/."""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_i_frontier_70b_235b import (
    ensure_sharded, remove_files, run_bench_cpu, run_spec_case, SPEC_PROMPTS
)

RES_DIR = "/data/results"
os.makedirs(RES_DIR, exist_ok=True)
GCS_DEST = "gs://heteroserve-gcp-20261120-hpc/results/hs-frontier-235b"


def gcs_sync():
    subprocess.run(
        f"gcloud storage cp {RES_DIR}/*.json {RES_DIR}/*.log {GCS_DEST}/ 2>/dev/null || true",
        shell=True, check=False
    )


def main():
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    out_path = f"{RES_DIR}/exp_i_235b_axion.json"
    out = {
        "vm_tag": "hs-frontier-235b",
        "hostname": os.uname().nodename,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "threads_default": threads,
        "lscpu": subprocess.check_output(["lscpu"], text=True),
        "meminfo_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3), 1),
        "bench_235b": [],
        "specdec_235b": [],
    }
    json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync()

    QWEN235_REPO = "unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF"
    QWEN235_REV = "437d6915c5c512869e4cf8b16b840bbe3fb172bc"

    qwen_drafts = [
        ("qwen3_0.6b_q8", "Qwen/Qwen3-0.6B-GGUF", "23749fefcc72300e3a2ad315e1317431b06b590a", "Qwen3-0.6B-Q8_0.gguf"),
        ("qwen3_1.7b_q8", "Qwen/Qwen3-1.7B-GGUF", "90862c4b9d2787eaed51d12237eafdfe7c5f6077", "Qwen3-1.7B-Q8_0.gguf"),
        ("qwen3_4b_q4km", "Qwen/Qwen3-4B-GGUF", "bc640142c66e1fdd12af0bd68f40445458f3869b", "Qwen3-4B-Q4_K_M.gguf"),
    ]
    draft_paths = {}
    for dname, drepo, drev, dfn in qwen_drafts:
        dp, dps, _ = ensure_sharded(drepo, drev, dfn)
        draft_paths[dname] = dp

    for qname in ("Q4_K_M", "IQ4_XS", "Q6_K"):
        first_p, all_ps, tot_b = ensure_sharded(QWEN235_REPO, QWEN235_REV, qname)
        t_list = sorted(set([8, 16, 32, threads])) if qname == "Q4_K_M" else [threads]
        for t in t_list:
            rows, err = run_bench_cpu(first_p, threads=t, p=512, n=128, d=0, reps=3)
            pp = [r["avg_ts"] for r in rows if r["n_prompt"] == 512 and r["n_gen"] == 0] if rows else []
            tg = [r["avg_ts"] for r in rows if r["n_gen"] == 128 and r["n_prompt"] == 0] if rows else []
            print(f"[235B-AXION] {qname:6s} t={t:2d} ({tot_b/1e9:.2f}GB): pp512={pp} tg128={tg}", flush=True)
            out["bench_235b"].append({
                "model": "qwen3_235b_a22b", "quant": qname, "size_gb": round(tot_b / 1e9, 2),
                "threads": t, "d": 0, "pp512_tps": pp[0] if pp else None, "tg128_tps": tg[0] if tg else None,
                "raw_rows": rows, "error": err
            })
            json.dump(out, open(out_path, "w"), indent=2)
            gcs_sync()

        if qname == "Q4_K_M":
            for d in (512, 2048, 4096, 8192):
                rows, err = run_bench_cpu(first_p, threads=threads, p=0, n=64, d=d, reps=3)
                tg = [r["avg_ts"] for r in rows if r["n_gen"] == 64] if rows else []
                print(f"[235B-KV] Q4_K_M d={d:4d}: tg64={tg}", flush=True)
                out["bench_235b"].append({
                    "model": "qwen3_235b_a22b", "quant": "Q4_K_M", "threads": threads, "d": d,
                    "tg64_tps": tg[0] if tg else None, "error": err
                })
                json.dump(out, open(out_path, "w"), indent=2)
            gcs_sync()

            sub_prompts = SPEC_PROMPTS[0:3] + SPEC_PROMPTS[5:8] + SPEC_PROMPTS[10:13]
            base235 = run_spec_case(first_p, None, threads, k_draft=0, n_gen=64, prompts=sub_prompts)
            out["specdec_235b"].append({"target": "qwen3_235b_q4km", "draft": "none_baseline", **base235})
            print(f"[SPEC-235B] baseline: mean_tps={base235['mean_tps']}", flush=True)
            json.dump(out, open(out_path, "w"), indent=2)
            gcs_sync()

            for dname in ("qwen3_0.6b_q8", "qwen3_1.7b_q8", "qwen3_4b_q4km"):
                dp = draft_paths[dname]
                for k in (4, 8, 16):
                    res = run_spec_case(first_p, dp, threads, k_draft=k, n_gen=64, prompts=sub_prompts)
                    speedup = round(res["mean_tps"] / base235["mean_tps"], 3) if res["mean_tps"] and base235["mean_tps"] else None
                    res["speedup_vs_base"] = speedup
                    out["specdec_235b"].append({"target": "qwen3_235b_q4km", "draft": dname, **res})
                    print(f"[SPEC-235B] draft={dname:15s} k={k:2d}: accept={res['mean_accept_pct']}% tps={res['mean_tps']} speedup={speedup}x", flush=True)
                    json.dump(out, open(out_path, "w"), indent=2)
                    gcs_sync()

        remove_files(all_ps)

    # Also run complete 2D Speculative Decoding Acceptance Matrix on Qwen3-32B Q4_K_M & Llama-3.3-70B Q4_K_M!
    sub_prompts = SPEC_PROMPTS[0:3] + SPEC_PROMPTS[5:8] + SPEC_PROMPTS[10:13]
    print("\n=== 2D SPECDEC MATRIX: Qwen3-32B Q4_K_M ===", flush=True)
    q32_p, q32_ps, _ = ensure_sharded("Qwen/Qwen3-32B-GGUF", "938a7432affaec9157f883a87164e2646ae17555", "Qwen3-32B-Q4_K_M.gguf")
    base32 = run_spec_case(q32_p, None, threads, k_draft=0, n_gen=96, prompts=sub_prompts)
    out["specdec_235b"].append({"target": "qwen3_32b_q4km", "draft": "none_baseline", **base32})
    print(f"[SPEC-32B] baseline: mean_tps={base32['mean_tps']}", flush=True)
    # Add 8B draft too
    d8p, d8ps, _ = ensure_sharded("Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974", "Qwen3-8B-Q4_K_M.gguf")
    draft_paths["qwen3_8b_q4km"] = d8p
    for dname in ("qwen3_0.6b_q8", "qwen3_1.7b_q8", "qwen3_4b_q4km", "qwen3_8b_q4km"):
        for k in (4, 8, 16):
            res = run_spec_case(q32_p, draft_paths[dname], threads, k_draft=k, n_gen=96, prompts=sub_prompts)
            speedup = round(res["mean_tps"] / base32["mean_tps"], 3) if res["mean_tps"] and base32["mean_tps"] else None
            res["speedup_vs_base"] = speedup
            out["specdec_235b"].append({"target": "qwen3_32b_q4km", "draft": dname, **res})
            print(f"[SPEC-32B] draft={dname:15s} k={k:2d}: accept={res['mean_accept_pct']}% tps={res['mean_tps']} speedup={speedup}x", flush=True)
            json.dump(out, open(out_path, "w"), indent=2)
            gcs_sync()
    remove_files(q32_ps + d8ps)

    print("\n=== 2D SPECDEC MATRIX: Llama-3.3-70B Q4_K_M ===", flush=True)
    l70_p, l70_ps, _ = ensure_sharded("bartowski/Llama-3.3-70B-Instruct-GGUF", "b6c5c9f176f3279204034e1d16d393105e95cb88", "Llama-3.3-70B-Instruct-Q4_K_M.gguf")
    base70 = run_spec_case(l70_p, None, threads, k_draft=0, n_gen=96, prompts=sub_prompts)
    out["specdec_235b"].append({"target": "llama33_70b_q4km", "draft": "none_baseline", **base70})
    print(f"[SPEC-70B] baseline: mean_tps={base70['mean_tps']}", flush=True)
    for dname, drepo, drev, dfn in [
        ("llama32_1b_q8", "bartowski/Llama-3.2-1B-Instruct-GGUF", "067b946cf014b7c697f3654f621d577a3e3afd1c", "Llama-3.2-1B-Instruct-Q8_0.gguf"),
        ("llama32_3b_q4km", "bartowski/Llama-3.2-3B-Instruct-GGUF", "5ab33fa94d1d04e903623ae72c95d1696f09f9e8", "Llama-3.2-3B-Instruct-Q4_K_M.gguf"),
        ("llama31_8b_q4km", "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "bf5b95e96dac0462e2a09145ec66cae9a3f12067", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
    ]:
        dp, dps, _ = ensure_sharded(drepo, drev, dfn)
        for k in (4, 8, 16):
            res = run_spec_case(l70_p, dp, threads, k_draft=k, n_gen=96, prompts=sub_prompts)
            speedup = round(res["mean_tps"] / base70["mean_tps"], 3) if res["mean_tps"] and base70["mean_tps"] else None
            res["speedup_vs_base"] = speedup
            out["specdec_235b"].append({"target": "llama33_70b_q4km", "draft": dname, **res})
            print(f"[SPEC-70B] draft={dname:15s} k={k:2d}: accept={res['mean_accept_pct']}% tps={res['mean_tps']} speedup={speedup}x", flush=True)
            json.dump(out, open(out_path, "w"), indent=2)
            gcs_sync()
        remove_files(dps)
    remove_files(l70_ps)

    print(f"=== PILLAR I-235B + 2D SPECDEC COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
