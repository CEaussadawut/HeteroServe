#!/usr/bin/env python3
"""Experiment A (cloud cluster): the planner's time model against the measured placements, recomputed from the raw files.

    python3 predict_A_20261120.py            # run from this folder; prints the table saved in predict_A_20261120.txt

Written 2026-11-20 because exp_cloud_A_external_validity.json holds the measured times only: the per-placement predictions
behind SUMMARY.md's "4.0 % median error" were computed in the session and never saved.

Model (the planner's decode rule, sequential ring, one request): a node holding k of n layers pays k/n of its own measured
single-node time per token (llama-bench tg128, -r 3, the thread count the cluster run used: c2d t=4, c3 t=11, t2a t=16),
plus one round trip per worker per token (the RTT1 rule adopted on 9 Oct 2026; RTTs measured in exp_cloud_C_scaleout.json).
The hidden state (4 x d_model bytes) adds about 0.02 ms on the VPC and is left out. Layers follow the cluster script's
-ngl/-ts: the host keeps the first n - ngl layers and the workers share ngl in --rpc order by -ts.

Only placements whose every node has a single-node profile of that model can be predicted: Qwen3-14B has no profile and
the e2 worker has none for any large model, so the 14B rows and every plan with e2 are measured but not predicted."""
import json, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
L = {"qwen35_9b_q4km": 32, "qwen3_30b_q6k": 48, "qwen36_35b_q6k": 40, "qwen3_32b_q6k": 64}
NGL_FAST3 = {"qwen35_9b_q4km": 24, "qwen3_30b_q6k": 36, "qwen36_35b_q6k": 30, "qwen3_32b_q6k": 48}

prof = {}
for f, node, t in [("exp_single_conc_c2d_8.json", "c2d", "4"), ("exp_single_conc_c3_22.json", "c3", "11"),
                   ("exp_single_conc_t2a_16.json", "t2a", "16")]:
    d = json.load(open(os.path.join(HERE, f)))
    for mk, rows in d["llama_bench"][t].items():
        for r in rows:
            if r["n_gen"] == 128 and r["n_prompt"] == 0:
                prof[(node, mk)] = 1000.0 / r["avg_ts"]
meas = {(p["model"], p["label"]): p["tpot_mean_ms"]
        for p in json.load(open(os.path.join(HERE, "exp_cloud_A_external_validity.json")))["placements"]}
rtt = json.load(open(os.path.join(HERE, "exp_cloud_C_scaleout.json")))["rtts_ms"]


def split(n, ngl, ts):
    w = [int(x) for x in ts.split(",")]
    out, acc = [], 0
    for i in range(len(w)):
        k = round(ngl * sum(w[:i + 1]) / sum(w)) - acc
        out.append(k)
        acc += k
    return n - ngl, out


rows = []
for mk, n in L.items():
    for lbl, nodes, ngl, ts in [("host_alone_c2d", [], 0, ""), ("fastest_node_c3", ["c3"], n, "1"),
                                ("weighted_fast3", ["c3", "t2a"], NGL_FAST3[mk], "2,1")]:
        if (mk, lbl) not in meas:
            continue
        host, ws = split(n, ngl, ts) if nodes else (n, [])
        pred = host / n * prof[("c2d", mk)] + sum(k / n * prof[(nd, mk)] for nd, k in zip(nodes, ws)) \
            + sum(rtt[nd] for nd in nodes)
        rows.append((mk, lbl, host, ws, meas[(mk, lbl)], pred, (pred - meas[(mk, lbl)]) / meas[(mk, lbl)] * 100))

print("%-16s %-16s %-6s %-10s %9s %9s %8s" % ("model", "placement", "c2d", "workers", "measured", "predicted", "error"))
for mk, lbl, host, ws, m, p, e in rows:
    print("%-16s %-16s %-6d %-10s %9.2f %9.2f %+7.1f%%" % (mk, lbl, host, ws, m, p, e))
multi = [abs(r[6]) for r in rows if r[1] == "weighted_fast3"]
print("\nmulti-node placements (c2d + c3 + t2a): |error| %s, median %.1f %%"
      % (", ".join("%.1f" % x for x in multi), statistics.median(multi)))
print("all %d predictable placements: median |error| %.1f %%" % (len(rows), statistics.median(abs(r[6]) for r in rows)))
order_ok = []
for mk in L:
    got = [(lbl, m, p) for k, lbl, _, _, m, p, _ in rows if k == mk]
    order_ok.append([g[0] for g in sorted(got, key=lambda g: g[1])] == [g[0] for g in sorted(got, key=lambda g: g[2])])
print("predicted order of the predictable placements equals the measured order: %d of %d models" % (sum(order_ok), len(order_ok)))
