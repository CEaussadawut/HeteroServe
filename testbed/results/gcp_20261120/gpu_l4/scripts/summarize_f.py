#!/usr/bin/env python3
"""Experiment F's numbers for the thesis: llama-bench rows per model, and THB per million output tokens on g2-standard-4
from llama-server's aggregate decode rate (the same rule as table 4.36: price per hour / tokens per hour).

    python3 summarize_f.py testbed/results/gcp_20261120/exp_gpu_l4.json"""
import json, sys

OD, SPOT = 29.21, 17.53            # THB/h for g2-standard-4 (testbed/results/gcp_20261120/gcp_prices_g2_l4.txt)
d = json.load(open(sys.argv[1]))
print("GPU:", d.get("gpu"), "| n-cpu-moe flag:", d.get("n_cpu_moe_flag"))
for k, rows in d["llama_bench"].items():
    pp = [x for x in rows if x.get("n_prompt") == 512 and x.get("n_gen") == 0]
    tg = [x for x in rows if x.get("n_gen") == 128 and x.get("n_prompt") == 0]
    print("%-16s cfg %-12s pp512 %8.1f ± %5.1f   tg128 %7.2f ± %4.2f tok/s   reps %s   (failed first: %s)" % (
        k, d["bench_cfg"][k], pp[0]["avg_ts"], pp[0]["stddev_ts"], tg[0]["avg_ts"], tg[0]["stddev_ts"],
        len(tg[0].get("samples_ts", [])) or "?", d.get("bench_failures", {}).get(k, [])))
for k, by in d.get("concurrency", {}).items():
    for npk, r in sorted(by.items(), key=lambda kv: int(kv[0])):
        if "error" in r:
            print("%-16s np=%s ERROR %s" % (k, npk, r["error"])); continue
        dec = r["median_decode_agg_tok_s"]
        print("%-16s np=%s cfg %-12s agg decode %7.2f  e2e %7.2f tok/s  TTFT %.2f s  -> %6.1f / %6.1f THB per 1M (OD / Spot)" % (
            k, npk, r["gpu_cfg"], dec, r["median_e2e_tok_s"], r["median_ttft_ms"] / 1000,
            OD / (dec * 3600 / 1e6), SPOT / (dec * 3600 / 1e6)))
