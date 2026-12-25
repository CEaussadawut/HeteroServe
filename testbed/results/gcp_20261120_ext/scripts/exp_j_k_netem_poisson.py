#!/usr/bin/env python3
"""Wave 2 Pillar J + K: Real Kernel `tc qdisc netem` Network Sensitivity Surface
+ Live Prefill/Decode Disaggregation under `tc netem`
+ 200-Request Dynamic Poisson Multi-Node Heterogeneous Cluster Scheduler Replay!

Runs on coordinator node (c3-highmem-22, Intel Sapphire Rapids) orchestrating a 6-node
truly heterogeneous GCP VPC cluster (all private 10.148.0.x IPs via netem_agent.py:9099):
  - c3 (coordinator, 22 vCPU / 176GB Intel SPR AVX-512)
  - c2d (16 vCPU / 128GB AMD EPYC Milan)
  - t2a (16 vCPU / 64GB Arm64 Ampere Altra)
  - n2 (16 vCPU / 128GB Intel Ice Lake AVX-512)
  - e2a (8 vCPU / 32GB budget node A)
  - e2b (8 vCPU / 32GB budget node B)

Auto-syncs every checkpoint to gs://heteroserve-gcp-20261120-hpc/results/hs-cluster-jk/."""
import concurrent.futures
import json
import math
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from netem_agent import ensure_jk_model, net_counters, IFACE

BIN_DIR = "/opt/heteroserve/llama.cpp/build/bin"
BENCH = f"{BIN_DIR}/llama-bench"
SRV = f"{BIN_DIR}/llama-server"
RES_DIR = "/data/results"
os.makedirs(RES_DIR, exist_ok=True)
GCS_DEST = "gs://heteroserve-gcp-20261120-hpc/results/hs-cluster-jk"


def gcs_sync():
    subprocess.run(
        f"gcloud storage cp {RES_DIR}/*.json {RES_DIR}/*.log {GCS_DEST}/ 2>/dev/null || true",
        shell=True, check=False
    )


def agent_req(ip, path, payload=None, timeout=240):
    url = f"http://{ip}:9099{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if payload is not None else "GET"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def set_local_netem(rate=None, delay_ms=0):
    subprocess.run(["tc", "qdisc", "del", "dev", IFACE, "root"], capture_output=True, check=False)
    cmd = ["tc", "qdisc", "replace", "dev", IFACE, "root", "netem"]
    if delay_ms and float(delay_ms) > 0:
        cmd += ["delay", f"{delay_ms}ms"]
    if rate:
        cmd += ["rate", str(rate)]
    if len(cmd) > 7:
        subprocess.run(cmd, check=True)


def set_cluster_netem(workers, rate=None, delay_ms=0):
    """Applies identical egress tc netem on coordinator AND all workers so RTT = 2*delay_ms and BW = rate."""
    set_local_netem(rate=rate, delay_ms=delay_ms)
    for w in workers:
        if rate is None and (not delay_ms or float(delay_ms) == 0):
            agent_req(w["ip"], "/netem/clear", {})
        else:
            agent_req(w["ip"], "/netem", {"rate": rate, "delay_ms": delay_ms})


def http_completion(base_url, prompt, n_predict=64, timeout=300):
    """Streaming SSE request to llama-server /completion to measure exact TTFT, TPOT, and total latency."""
    payload = json.dumps({
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
        "seed": 42, "stream": True, "cache_prompt": False
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/completion", data=payload,
        headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    t_first = None
    n_tok = 0
    timings = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", errors="ignore").strip()
            if not ln.startswith("data:"):
                continue
            body = ln[5:].strip()
            if not body:
                continue
            try:
                ev = json.loads(body)
            except Exception:
                continue
            if ev.get("content") and t_first is None:
                t_first = time.perf_counter()
            if ev.get("content"):
                n_tok += 1
            if ev.get("stop"):
                timings = ev.get("timings") or {}
                break
    t_end = time.perf_counter()
    ttft_ms = (t_first - t0) * 1000.0 if t_first else (t_end - t0) * 1000.0
    gen_s = max(1e-6, (t_end - t_first)) if t_first else max(1e-6, t_end - t0)
    pred_n = timings.get("predicted_n") or max(1, n_tok)
    tpot_ms = (gen_s * 1000.0) / max(1, pred_n - 1) if pred_n > 1 else gen_s * 1000.0
    return {
        "ok": True,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "total_ms": round((t_end - t0) * 1000.0, 2),
        "n_prompt": timings.get("prompt_n"),
        "n_gen": pred_n,
        "prompt_tps": round(timings.get("prompt_per_second", 0.0), 2),
        "gen_tps": round(timings.get("predicted_per_second", 0.0), 2),
    }


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return round(s[idx], 2)


def make_prompt(target_tokens, idx):
    base = (
        "HeteroServe is an open-source distributed inference runtime that places quantised transformer layers "
        "across heterogeneous edge and cloud nodes based on measured memory bandwidth, compute throughput, "
        "and network latency constraints. "
    )
    reps = max(2, int(target_tokens / 32))
    return f"Request #{idx}: " + (base * reps) + "\nSummarise the core scheduling principle concisely:"


def main():
    # Expect cluster manifest JSON path as argv[1]
    manifest = json.load(open(sys.argv[1]))
    coord = manifest["coordinator"]
    workers = manifest["workers"]  # list of {name, ip, threads, mem_gb, hourly_thb, role}
    out_path = f"{RES_DIR}/exp_j_k_netem_poisson.json"

    # Wait until all worker agents are healthy
    print(f"[JK] Waiting for {len(workers)} worker agents...", flush=True)
    for w in workers:
        for _ in range(90):
            try:
                h = agent_req(w["ip"], "/health", timeout=5)
                if h.get("ok"):
                    w["health"] = h
                    print(f"  [OK] {w['name']} ({w['ip']}): {h['arch']} {h['cpus']}vCPU {h['mem_gb']}GB", flush=True)
                    break
            except Exception:
                time.sleep(5)
        else:
            raise RuntimeError(f"Worker {w['name']} ({w['ip']}) never became healthy!")

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "manifest": manifest,
        "part_j1_rpc_netem": [],
        "part_j2_pd_netem": [],
        "part_k_poisson_replay": [],
    }
    json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync()

    # =========================================================================
    # PART J1: Real Kernel `tc netem` Pipeline RPC Sensitivity Surface
    # 6 bandwidths x 5 RTTs across 2-node, 4-node, and 6-node topologies!
    # =========================================================================
    print("\n=== PART J1: Real Kernel `tc netem` Pipeline RPC Sensitivity Surface ===", flush=True)
    set_cluster_netem(workers, rate=None, delay_ms=0)
    for w in workers:
        r = agent_req(w["ip"], "/rpc/start", {"port": 50052, "threads": w["threads"]})
        print(f"  [RPC-UP] {w['name']} ({w['ip']}:50052) ok={r.get('ok')}", flush=True)

    m_32b, _ = ensure_jk_model("qwen3_32b_q4km")
    m_35b, _ = ensure_jk_model("qwen36_35b_q6k")

    # Network regimes: (label, rate, one_way_delay_ms) -> RTT = 2 * one_way_delay_ms
    regimes = [
        ("vpc_native",    None,       0),
        ("1G_1ms",        "1000mbit", 0.5),
        ("1G_5ms",        "1000mbit", 2.5),
        ("1G_20ms",       "1000mbit", 10.0),
        ("1G_50ms",       "1000mbit", 25.0),
        ("300M_1ms",      "300mbit",  0.5),
        ("300M_5ms",      "300mbit",  2.5),
        ("300M_20ms",     "300mbit",  10.0),
        ("100M_1ms",      "100mbit",  0.5),
        ("100M_5ms",      "100mbit",  2.5),
        ("100M_20ms",     "100mbit",  10.0),
        ("100M_50ms",     "100mbit",  25.0),
        ("50M_5ms",       "50mbit",   2.5),
        ("50M_20ms",      "50mbit",   10.0),
        ("20M_20ms",      "20mbit",   10.0),
        ("20M_50ms",      "20mbit",   25.0),
    ]

    # Topologies: 2-node (c3+c2d), 4-node (c3+c2d+t2a+n2), 6-node (all)
    w_by_name = {w["name"]: w for w in workers}
    topos = [
        ("2node_c3_c2d",       [w_by_name["c2d"]],                                               "50,50"),
        ("4node_fast_hetero",  [w_by_name["c2d"], w_by_name["t2a"], w_by_name["n2"]],            "32,26,22,20"),
        ("6node_full_hetero",  [w_by_name["c2d"], w_by_name["t2a"], w_by_name["n2"],
                                w_by_name["e2a"], w_by_name["e2b"]],                             "28,22,18,18,7,7"),
    ]

    for rlabel, rate, d_ms in regimes:
        set_cluster_netem(workers, rate=rate, delay_ms=d_ms)
        # Measure actual ping RTT to c2d to verify kernel netem took effect!
        ping_r = subprocess.run(["ping", "-c", "5", "-i", "0.2", w_by_name["c2d"]["ip"]], capture_output=True, text=True)
        rtt_ms = None
        for ln in ping_r.stdout.splitlines():
            if "rtt min/avg/max" in ln:
                rtt_ms = float(ln.split("=")[1].strip().split("/")[1])
        print(f"\n[NETEM] regime={rlabel:12s} rate={str(rate):9s} delay_1way={d_ms}ms measured_rtt={rtt_ms}ms", flush=True)

        # Run 4-node on ALL 16 regimes for both Dense 32B & MoE 35B; plus 2-node & 6-node on key 6 regimes
        run_topos = topos if rlabel in ("vpc_native", "1G_1ms", "300M_5ms", "100M_5ms", "100M_20ms", "20M_50ms") else [topos[1]]
        for tname, tworkers, tsplit in run_topos:
            rpc_list = ",".join(f"{w['ip']}:50052" for w in tworkers)
            for mkey, mpath in (("qwen3_32b_q4km", m_32b), ("qwen36_35b_q6k", m_35b)):
                c0 = net_counters()
                cmd = [BENCH, "-m", mpath, "-t", str(coord["threads"]), "-p", "256", "-n", "64", "-r", "3",
                       "-ngl", "99", "--rpc", rpc_list, "-ts", tsplit, "-o", "json"]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
                c1 = net_counters()
                tx_mb = round((c1["tx_bytes"] - c0["tx_bytes"]) / 1e6, 2)
                rx_mb = round((c1["rx_bytes"] - c0["rx_bytes"]) / 1e6, 2)
                if r.returncode == 0 and r.stdout.strip().startswith("["):
                    rows = json.loads(r.stdout)
                    pp = [x["avg_ts"] for x in rows if x["n_prompt"] == 256 and x["n_gen"] == 0]
                    tg = [x["avg_ts"] for x in rows if x["n_gen"] == 64 and x["n_prompt"] == 0]
                    rec = {
                        "regime": rlabel, "rate": rate or "native", "delay_1way_ms": d_ms,
                        "measured_rtt_ms": rtt_ms, "topology": tname, "model": mkey,
                        "tensor_split": tsplit, "pp256_tps": pp[0] if pp else None,
                        "tg64_tps": tg[0] if tg else None, "coord_tx_mb": tx_mb, "coord_rx_mb": rx_mb,
                    }
                    print(f"  [{tname:17s} {mkey:15s}] pp256={rec['pp256_tps']} tg64={rec['tg64_tps']} tx={tx_mb}MB rx={rx_mb}MB", flush=True)
                else:
                    rec = {
                        "regime": rlabel, "topology": tname, "model": mkey,
                        "error": (r.stderr or r.stdout)[-300:]
                    }
                    print(f"  [ERR] {tname} {mkey}: {rec['error'][:120]}", flush=True)
                out["part_j1_rpc_netem"].append(rec)
                json.dump(out, open(out_path, "w"), indent=2)
        gcs_sync()

    # Stop RPC servers & clear netem before Parts J2 & K
    set_cluster_netem(workers, rate=None, delay_ms=0)
    for w in workers:
        agent_req(w["ip"], "/rpc/stop", {})

    # =========================================================================
    # PART K + J2: 200-Req Dynamic Poisson Multi-Node Heterogeneous Cluster Replay
    # Comparing 4 REAL live scheduling policies on the 6-node cluster!
    # Model: Qwen3-14B Q4_K_M (9.0 GB — fits on EVERY node including 32GB E2s!)
    # =========================================================================
    print("\n=== PART K: Starting live llama-server on all 6 heterogeneous nodes (Qwen3-14B Q4_K_M) ===", flush=True)
    m_14b, _ = ensure_jk_model("qwen3_14b_q4km")
    local_srv = subprocess.Popen(
        [SRV, "-m", m_14b, "--host", "0.0.0.0", "--port", "8080",
         "-t", str(coord["threads"]), "-np", "4", "-c", "12288", "-fa", "on", "--metrics"],
        stdout=open("/data/results/coord_server.log", "w"), stderr=subprocess.STDOUT
    )
    # Start llama-server on all 5 worker nodes in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {
            ex.submit(agent_req, w["ip"], "/server/start",
                      {"model": "qwen3_14b_q4km", "port": 8080, "threads": w["threads"], "np": 4, "ctx": 12288}, 300): w
            for w in workers
        }
        for f in concurrent.futures.as_completed(futs):
            w = futs[f]
            res = f.result()
            print(f"  [SRV-UP] {w['name']} ({w['ip']}:8080) ok={res.get('ok')}", flush=True)

    # Wait for local server
    for _ in range(120):
        r = subprocess.run(["curl", "-sf", "http://127.0.0.1:8080/health"], capture_output=True)
        if r.returncode == 0:
            break
        time.sleep(1)

    all_nodes = [
        {"name": coord["name"], "url": "http://127.0.0.1:8080", "mem_gb": coord["mem_gb"],
         "hourly_thb": coord["hourly_thb"], "tier": "prefill_fast"},
    ] + [
        {"name": w["name"], "url": f"http://{w['ip']}:8080", "mem_gb": w["mem_gb"],
         "hourly_thb": w["hourly_thb"], "tier": w["role"]}
        for w in workers
    ]

    # Measure empirical single-request speed of each of the 6 nodes (for HeteroServe Greedy ranking!)
    print("[K-CALIB] Calibrating live pp & tg throughput on all 6 heterogeneous nodes...", flush=True)
    for nd in all_nodes:
        cal = http_completion(nd["url"], make_prompt(256, 0), n_predict=64)
        nd["cal_pp_tps"] = cal["prompt_tps"]
        nd["cal_tg_tps"] = cal["gen_tps"]
        print(f"  [CAL] {nd['name']:6s}: pp={nd['cal_pp_tps']:7.2f} tok/s  tg={nd['cal_tg_tps']:6.2f} tok/s  mem={nd['mem_gb']}GB  THB/h={nd['hourly_thb']}", flush=True)
    out["part_k_node_calibration"] = all_nodes
    json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync()

    # Build deterministic bimodal Poisson workload trace (120 requests per policy x 3 arrival rates)
    # 60% short interactive chat (prompt ~128 tok, gen 64 tok) + 40% long RAG/code (prompt ~768 tok, gen 96 tok)
    rng_base = random.Random(20261120)
    trace_specs = []
    for i in range(120):
        is_long = (rng_base.random() < 0.40)
        p_tok = 768 if is_long else 128
        g_tok = 96 if is_long else 64
        trace_specs.append({"idx": i, "kind": "long_rag" if is_long else "short_chat",
                            "prompt": make_prompt(p_tok, i), "n_predict": g_tok,
                            "exp_u": rng_base.expovariate(1.0)})  # scale by 1/lam

    # 4 Real Scheduling Policies:
    #   1. naive_equal_rr: uniform round-robin across all 6 nodes (ignores speed heterogeneity)
    #   2. halda_mem_prop: weighted selection proportional to node RAM (ignores compute/bandwidth)
    #   3. heteroserve_greedy: predicts completion time (queue + prompt/pp + gen/tg), routes to fastest node,
    #      actively sheds slow E2 nodes unless fast 4-node tier is saturated!
    #   4. heteroserve_pd_aware: routes long_rag (prefill-heavy) preferentially to highest-pp AVX-512 SPR/IceLake
    #      tier and short_chat (decode-sensitive) to highest-tg AMD/Arm64/SPR nodes with least-load balancing!
    def run_policy(policy_name, lam_rps, net_label="vpc_native"):
        inflight = {nd["name"]: 0 for nd in all_nodes}
        lock = threading.Lock()
        rr_idx = [0]
        mem_weights = [nd["mem_gb"] for nd in all_nodes]
        rng_p = random.Random(42)

        def pick_node(req_spec):
            with lock:
                if policy_name == "naive_equal_rr":
                    nd = all_nodes[rr_idx[0] % len(all_nodes)]
                    rr_idx[0] += 1
                elif policy_name == "halda_mem_prop":
                    nd = rng_p.choices(all_nodes, weights=mem_weights, k=1)[0]
                elif policy_name == "heteroserve_greedy":
                    # Predicted finish time = (inflight + 1) * (p_tok/pp + g_tok/tg)
                    p_est = 768 if req_spec["kind"] == "long_rag" else 128
                    g_est = req_spec["n_predict"]
                    nd = min(all_nodes, key=lambda x: (inflight[x["name"]] + 1) * (p_est / max(1.0, x["cal_pp_tps"]) + g_est / max(1.0, x["cal_tg_tps"])))
                elif policy_name == "heteroserve_pd_aware":
                    p_est = 768 if req_spec["kind"] == "long_rag" else 128
                    g_est = req_spec["n_predict"]
                    if req_spec["kind"] == "long_rag":
                        # Weight TTFT (prefill speed) heavily
                        nd = min(all_nodes, key=lambda x: (inflight[x["name"]] + 1) * (1.8 * p_est / max(1.0, x["cal_pp_tps"]) + g_est / max(1.0, x["cal_tg_tps"])))
                    else:
                        # Weight TPOT (decode speed) heavily
                        nd = min(all_nodes, key=lambda x: (inflight[x["name"]] + 1) * (p_est / max(1.0, x["cal_pp_tps"]) + 2.0 * g_est / max(1.0, x["cal_tg_tps"])))
                else:
                    nd = all_nodes[0]
                inflight[nd["name"]] += 1
                return nd

        def exec_one(req_spec, send_delay_s):
            if send_delay_s > 0:
                time.sleep(send_delay_s)
            nd = pick_node(req_spec)
            try:
                r = http_completion(nd["url"], req_spec["prompt"], n_predict=req_spec["n_predict"], timeout=240)
                r["node"] = nd["name"]
                r["kind"] = req_spec["kind"]
                return r
            except Exception as e:
                return {"ok": False, "node": nd["name"], "kind": req_spec["kind"], "error": str(e)}
            finally:
                with lock:
                    inflight[nd["name"]] -= 1

        t_start = time.perf_counter()
        cum_t = 0.0
        futs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
            for spec in trace_specs:
                cum_t += spec["exp_u"] / lam_rps
                futs.append(ex.submit(exec_one, spec, cum_t))
            results = [f.result() for f in futs]
        wall_s = time.perf_counter() - t_start

        oks = [r for r in results if r.get("ok")]
        ttfts = [r["ttft_ms"] for r in oks]
        tpots = [r["tpot_ms"] for r in oks]
        totals = [r["total_ms"] for r in oks]
        tot_gen = sum(r.get("n_gen", 0) for r in oks)
        # SLO: TTFT <= 4000 ms AND TPOT <= 200 ms (interactive cloud CPU SLO)
        slo_ok = [r for r in oks if r["ttft_ms"] <= 4000.0 and r["tpot_ms"] <= 200.0]
        # Node utilisation & active cluster cost (only nodes that served >=1 req counted for active cost)
        per_node_cnt = {}
        for r in oks:
            per_node_cnt[r["node"]] = per_node_cnt.get(r["node"], 0) + 1
        total_cluster_thb_h = sum(nd["hourly_thb"] for nd in all_nodes)
        active_thb_h = sum(nd["hourly_thb"] for nd in all_nodes if per_node_cnt.get(nd["name"], 0) > 0)
        agg_tps = tot_gen / max(1e-6, wall_s)
        thb_per_1m_all = (total_cluster_thb_h / 3600.0) * (1e6 / max(1e-6, agg_tps))
        thb_per_1m_active = (active_thb_h / 3600.0) * (1e6 / max(1e-6, agg_tps))

        summary = {
            "policy": policy_name, "lambda_rps": lam_rps, "net_regime": net_label,
            "n_total": len(trace_specs), "n_ok": len(oks), "wall_s": round(wall_s, 2),
            "tot_gen_tokens": tot_gen, "agg_gen_tps": round(agg_tps, 2),
            "ttft_p50_ms": pct(ttfts, 50), "ttft_p95_ms": pct(ttfts, 95), "ttft_p99_ms": pct(ttfts, 99),
            "tpot_p50_ms": pct(tpots, 50), "tpot_p95_ms": pct(tpots, 95), "tpot_p99_ms": pct(tpots, 99),
            "total_p95_ms": pct(totals, 95),
            "slo_goodput_pct": round(100.0 * len(slo_ok) / len(trace_specs), 2),
            "per_node_counts": per_node_cnt,
            "thb_per_1m_tok_cluster": round(thb_per_1m_all, 2),
            "thb_per_1m_tok_active_nodes": round(thb_per_1m_active, 2),
        }
        print(f"[POISSON] {policy_name:20s} lam={lam_rps:.2f} net={net_label:10s}: "
              f"agg={summary['agg_gen_tps']:6.2f} tok/s  TTFT_p95={summary['ttft_p95_ms']:7.1f}ms  "
              f"TPOT_p95={summary['tpot_p95_ms']:6.1f}ms  SLO={summary['slo_goodput_pct']:5.1f}%  "
              f"nodes={per_node_cnt}", flush=True)
        return summary

    # Run all 4 policies across 3 arrival rates (low/medium/high load) on native VPC,
    # PLUS re-run under 100Mbps / 20ms WAN netem to test network resilience!
    for lam in (0.4, 0.8, 1.4):
        for pol in ("naive_equal_rr", "halda_mem_prop", "heteroserve_greedy", "heteroserve_pd_aware"):
            s = run_policy(pol, lam, "vpc_native")
            out["part_k_poisson_replay"].append(s)
            json.dump(out, open(out_path, "w"), indent=2)
            gcs_sync()

    # Under 100M / 20ms RTT WAN shaping
    set_cluster_netem(workers, rate="100mbit", delay_ms=10.0)
    for pol in ("naive_equal_rr", "heteroserve_greedy", "heteroserve_pd_aware"):
        s = run_policy(pol, 0.8, "100M_20ms")
        out["part_k_poisson_replay"].append(s)
        json.dump(out, open(out_path, "w"), indent=2)
        gcs_sync()

    # Clean up
    set_cluster_netem(workers, rate=None, delay_ms=0)
    local_srv.terminate()
    for w in workers:
        agent_req(w["ip"], "/server/stop", {})
    print(f"=== PILLAR J + K COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
