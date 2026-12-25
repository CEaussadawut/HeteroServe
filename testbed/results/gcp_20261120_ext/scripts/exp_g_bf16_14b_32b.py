#!/usr/bin/env python3
"""Wave 3 Pillar G-Full: Completes TRUE BF16 Ground-Truth WikiText-2 (40x512 = 20,480 tok)
for Qwen3-14B and Qwen3-32B (completing 5/5 HeteroServe models against TRUE BF16 logits!).
Auto-syncs every quant checkpoint to gs://heteroserve-gcp-20261120-hpc/results/hs-bf16-14b-32b/."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_g_wikitext2_bf16 import RES_DIR, ensure_wikitext2, gcs_sync, run_suite


def main():
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    vm_tag = "hs-bf16-14b-32b"
    wt2 = ensure_wikitext2()
    out_path = f"{RES_DIR}/exp_g_wt2_bf16_14b_32b.json"
    all_res = {"group": "14B_32B_BF16", "threads": threads, "dataset": "wikitext-2-raw-v1 test", "chunks": 40, "ctx": 512, "suites": {}}

    suites = [
        ("qwen3_14b_bf16", "bartowski/Qwen_Qwen3-14B-GGUF", "bd080f768a6401c2d5a7fa53a2e50cd8218a9ce2",
         ("BF16", ["Qwen_Qwen3-14B-bf16.gguf"]),
         [("Q8_0", "Qwen_Qwen3-14B-Q8_0.gguf"), ("Q6_K", "Qwen_Qwen3-14B-Q6_K.gguf"),
          ("Q5_K_M", "Qwen_Qwen3-14B-Q5_K_M.gguf"), ("Q4_K_M", "Qwen_Qwen3-14B-Q4_K_M.gguf"),
          ("IQ4_XS", "Qwen_Qwen3-14B-IQ4_XS.gguf"), ("Q3_K_M", "Qwen_Qwen3-14B-Q3_K_M.gguf")],
         []),
        ("qwen3_32b_bf16", "bartowski/Qwen_Qwen3-32B-GGUF", "533fbb1ae5f2ce96c9171acc169e1f68f9352eca",
         ("BF16", ["Qwen_Qwen3-32B-bf16/Qwen_Qwen3-32B-bf16-00001-of-00002.gguf",
                   "Qwen_Qwen3-32B-bf16/Qwen_Qwen3-32B-bf16-00002-of-00002.gguf"]),
         [("Q8_0", "Qwen_Qwen3-32B-Q8_0.gguf"), ("Q6_K", "Qwen_Qwen3-32B-Q6_K.gguf"),
          ("Q5_K_M", "Qwen_Qwen3-32B-Q5_K_M.gguf"), ("Q4_K_M", "Qwen_Qwen3-32B-Q4_K_M.gguf"),
          ("IQ4_XS", "Qwen_Qwen3-32B-IQ4_XS.gguf"), ("Q3_K_M", "Qwen_Qwen3-32B-Q3_K_M.gguf")],
         []),
    ]

    for mname, repo, rev, bspec, qfiles, flags in suites:
        try:
            run_suite(vm_tag, mname, repo, rev, bspec, qfiles, flags, threads, 40, wt2, all_res, out_path)
        except Exception as e:
            print(f"[WT2-ERR] {mname}: {e}", flush=True)
            all_res["suites"][mname] = {"error": str(e)}
            json.dump(all_res, open(out_path, "w"), indent=2)
            gcs_sync(vm_tag)

    print(f"=== WT2 BF16 14B+32B DONE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
