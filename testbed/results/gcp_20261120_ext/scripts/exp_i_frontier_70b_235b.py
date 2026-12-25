#!/usr/bin/env python3
"""Wave 2 Pillar I: Frontier 70B Dense + 235B MoE + 2D Speculative Decoding Acceptance Matrix
on m3-ultramem-32 (32 vCPU / 976 GB RAM Intel Ice Lake AVX-512, asia-southeast1-b).
Measures:
  Part I1: Frontier llama-bench (-r 3) + KV depth (0..8192) + thread scaling (t=4,8,16,32)
           for Llama-3.3-70B-Instruct (IQ4_XS, Q4_K_M, Q6_K, Q8_0)
           AND Qwen3-235B-A22B-Instruct-2507 (IQ4_XS 125GB, Q4_K_M 142GB, Q6_K 193GB!)
           Directly validates Equation 1 (bandwidth roof) across 235B MoE (22B active) vs 70B dense!
  Part I2: 2D Speculative Decoding Acceptance Matrix (llama-speculative across 15 diverse prompts:
           5 code + 5 math + 5 prose, n=96 tokens each):
           - Qwen3-32B Q4_K_M x {Qwen3-0.6B Q8_0, Qwen3-1.7B Q8_0, Qwen3-4B Q4_K_M, Qwen3-8B Q4_K_M} x k in {4,8,16}
           - Llama-3.3-70B Q4_K_M x {Llama-3.2-1B Q8_0, Llama-3.2-3B Q4_K_M, Llama-3.1-8B Q4_K_M} x k in {4,8,16}
           - Qwen3-235B-A22B Q4_K_M x {Qwen3-0.6B Q8_0, Qwen3-1.7B Q8_0, Qwen3-4B Q4_K_M} x k in {4,8}
  Part I3: Frontier 70B Quantisation KLD on standard WikiText-2-raw (20 chunks x 512 = 10,240 tokens):
           Llama-3.3-70B-Instruct Q8_0 reference logits -> Q6_K, Q4_K_M, IQ4_XS.
Auto-syncs every checkpoint to gs://heteroserve-gcp-20261120-hpc/results/hs-frontier-m3/."""
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_models import ensure_hf_file

BIN_DIR = "/opt/heteroserve/llama.cpp/build/bin"
BENCH = f"{BIN_DIR}/llama-bench"
SPEC = f"{BIN_DIR}/llama-speculative"
PERP = f"{BIN_DIR}/llama-perplexity"
RES_DIR = "/data/results"
MOD_DIR = "/data/models"
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(MOD_DIR, exist_ok=True)
GCS_DEST = "gs://heteroserve-gcp-20261120-hpc/results/hs-frontier-m3"


def gcs_sync():
    subprocess.run(
        f"gcloud storage cp {RES_DIR}/*.json {RES_DIR}/*.log {GCS_DEST}/ 2>/dev/null || true",
        shell=True, check=False
    )


def hf_tree(repo, rev, subpath=""):
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}" + (f"/{subpath}" if subpath else "")
    items = json.loads(urllib.request.urlopen(url, timeout=30).read())
    return {it["path"]: {"sha256": (it.get("lfs") or {}).get("oid"), "size": (it.get("lfs") or {}).get("size") or it.get("size")}
            for it in items if it.get("type") == "file"}


def ensure_sharded(repo, rev, subpath_or_file):
    """Downloads either a single GGUF file or all shards inside a HF subdir with SHA-256 verification.
    Returns (first_shard_path, list_of_all_local_paths, total_bytes)."""
    if subpath_or_file.endswith(".gguf"):
        sub = os.path.dirname(subpath_or_file)
        tmap = hf_tree(repo, rev, sub)
        meta = tmap[subpath_or_file]
        dst = f"{MOD_DIR}/{os.path.basename(subpath_or_file)}"
        p, _ = ensure_hf_file(repo, rev, subpath_or_file, dst, expected_sha=meta["sha256"])
        return p, [p], os.path.getsize(p)
    else:
        tmap = hf_tree(repo, rev, subpath_or_file)
        ggufs = sorted([k for k in tmap if k.endswith(".gguf")])
        assert ggufs, f"No GGUFs in {repo}/{subpath_or_file}"
        paths = []
        tot = 0
        for g in ggufs:
            dst = f"{MOD_DIR}/{os.path.basename(g)}"
            p, _ = ensure_hf_file(repo, rev, g, dst, expected_sha=tmap[g]["sha256"])
            paths.append(p)
            tot += os.path.getsize(p)
        return paths[0], paths, tot


def remove_files(paths):
    for p in paths:
        if os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


def run_bench_cpu(model_path, threads=16, p=512, n=128, d=0, reps=3):
    cmd = [BENCH, "-m", model_path, "-t", str(threads), "-p", str(p), "-n", str(n), "-d", str(d), "-r", str(reps), "-o", "json"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip().startswith("["):
        return None, (r.stderr or r.stdout)[-400:]
    return json.loads(r.stdout), None


SPEC_PROMPTS = [
    # 5 Code prompts
    ("code", "Write a clean Python function implementing binary search on a sorted list of integers, including edge cases and docstring:\n```python\n"),
    ("code", "Implement a thread-safe LRU cache in Python using collections.OrderedDict and threading.Lock with get and put methods:\n```python\n"),
    ("code", "Write a C++17 function that computes the dot product of two float arrays using loop unrolling and returns a double:\n```cpp\n"),
    ("code", "Write a SQL query to find the top 3 departments by average employee salary where the department has at least 5 employees:\n```sql\n"),
    ("code", "Write a Python function to parse a JSON Lines file and compute the P50, P95, and P99 latency percentiles:\n```python\n"),
    # 5 Math / reasoning prompts
    ("math", "Solve step by step: A cluster has 4 servers with memory bandwidths 40, 80, 120, and 240 GB/s. If a 60 GB model is partitioned proportionally to bandwidth, how many GB does each server hold and what is the token generation speed?"),
    ("math", "Prove mathematically why the arithmetic mean of positive real numbers is always greater than or equal to the geometric mean for n=2, and give a concrete numerical example."),
    ("math", "A datacenter GPU draws 72 watts and generates 100 tokens per second, while an edge cluster draws 35 watts wall power and generates 12 tokens per second. Compute exact Joules per token for both and their ratio."),
    ("math", "Calculate the total KV-cache memory in gigabytes for a 64-layer transformer with 8 KV heads, head dimension 128, FP16 precision, context length 16384, and batch size 8. Show every step."),
    ("math", "If speculative decoding has draft length k=8 and token acceptance probability alpha=0.80, compute the expected number of accepted tokens per verification step using the geometric series formula."),
    # 5 Technical prose prompts
    ("prose", "Explain in clear technical prose why autoregressive LLM decoding is memory-bandwidth bound whereas prefill is compute bound, and how Mixture-of-Experts changes the active parameter ratio."),
    ("prose", "Compare pipeline parallelism, tensor parallelism, and prefill-decode disaggregation for serving 70B+ parameter models across heterogeneous nodes connected over Gigabit Ethernet."),
    ("prose", "Describe how FlashAttention reduces HBM memory traffic during long-context attention computation by tiling queries, keys, and values inside on-chip SRAM."),
    ("prose", "Summarise the trade-offs between Q8_0, Q6_K, Q4_K_M, and IQ4_XS post-training weight quantisation for both dense and Mixture-of-Experts language models."),
    ("prose", "Explain why homogeneous tensor-splitting policies severely underperform on heterogeneous clusters containing mixed x86 AVX-512, Arm64 NEON, and discrete GPU nodes."),
]


def run_spec_case(target_path, draft_path, threads, k_draft, n_gen=96, prompts=None):
    """Runs llama-speculative (or baseline k=0) across prompts and parses acceptance rate & tok/s."""
    prompts = prompts or SPEC_PROMPTS
    per_prompt = []
    for cat, pr in prompts:
        t0 = time.perf_counter()
        if k_draft == 0:
            # Autoregressive baseline via llama-speculative --draft-max 0 or llama-completion
            cli = f"{BIN_DIR}/llama-completion" if os.path.exists(f"{BIN_DIR}/llama-completion") else f"{BIN_DIR}/llama-cli"
            cmd = [cli, "-m", target_path, "-t", str(threads), "-n", str(n_gen),
                   "--temp", "0", "--seed", "42", "-no-cnv", "--no-display-prompt", "-p", pr]
        else:
            cmd = [SPEC, "-m", target_path, "-md", draft_path, "-t", str(threads), "-td", str(min(threads, 16)),
                   "-n", str(n_gen), "--spec-draft-n-max", str(k_draft), "--temp", "0", "--seed", "42", "-p", pr]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        wall = time.perf_counter() - t0
        txt = r.stdout + "\n" + r.stderr
        rec = {"cat": cat, "wall_s": round(wall, 3), "rc": r.returncode}
        # Parse llama-speculative stats
        m_acc = re.search(r"accept\s*=\s*([\d.]+)%", txt)
        m_nd = re.search(r"n_drafted\s*=\s*(\d+)", txt)
        m_na = re.search(r"n_accept\s*=\s*(\d+)", txt)
        m_ndec = re.search(r"decoded\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+seconds,\s+speed:\s+([\d.]+)\s+t/s", txt)
        m_eval = re.search(r"eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*runs.*?([\d.]+)\s*tokens per second", txt)
        if m_acc:
            rec["accept_pct"] = float(m_acc.group(1))
        if m_nd:
            rec["n_drafted"] = int(m_nd.group(1))
        if m_na:
            rec["n_accept"] = int(m_na.group(1))
        if m_ndec:
            rec["n_decoded"] = int(m_ndec.group(1))
            rec["decode_s"] = float(m_ndec.group(2))
            rec["tok_s"] = float(m_ndec.group(3))
        elif m_eval:
            rec["n_decoded"] = int(m_eval.group(1))
            rec["tok_s"] = float(m_eval.group(2))
        if "tok_s" not in rec:
            rec["tail"] = txt[-300:]
        per_prompt.append(rec)

    tps_vals = [x["tok_s"] for x in per_prompt if "tok_s" in x]
    acc_vals = [x["accept_pct"] for x in per_prompt if "accept_pct" in x]
    by_cat = {}
    for cat in ("code", "math", "prose"):
        cv = [x["tok_s"] for x in per_prompt if x["cat"] == cat and "tok_s" in x]
        ca = [x["accept_pct"] for x in per_prompt if x["cat"] == cat and "accept_pct" in x]
        by_cat[cat] = {
            "mean_tps": round(statistics.mean(cv), 3) if cv else None,
            "mean_accept_pct": round(statistics.mean(ca), 2) if ca else None,
        }
    return {
        "k_draft": k_draft,
        "n_prompts": len(prompts),
        "n_ok": len(tps_vals),
        "mean_tps": round(statistics.mean(tps_vals), 3) if tps_vals else None,
        "median_tps": round(statistics.median(tps_vals), 3) if tps_vals else None,
        "mean_accept_pct": round(statistics.mean(acc_vals), 2) if acc_vals else None,
        "by_category": by_cat,
        "per_prompt": per_prompt,
    }


def ensure_wikitext2():
    dst = "/data/wikitext-2-raw/wiki.test.raw"
    if os.path.exists(dst) and os.path.getsize(dst) > 500000:
        return dst
    zpath = "/data/wikitext-2-raw-v1.zip"
    urllib.request.urlretrieve("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", zpath)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall("/data/")
    return dst


def parse_ppl(text):
    out = {}
    for k, pat in [
        ("ppl", r"(?:Final estimate:\s*PPL\s*=|Mean PPL\(Q\)\s*:)\s*([\d.]+)"),
        ("ppl_base", r"Mean PPL\(base\)\s*:\s*([\d.]+)"),
        ("ppl_ratio", r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([\d.]+)"),
        ("mean_kld", r"Mean\s+KLD\s*:\s*([0-9.eE+-]+)"),
        ("kld_p99", r"99\.0%\s+KLD\s*:\s*([0-9.eE+-]+)"),
        ("max_kld", r"Maximum\s+KLD\s*:\s*([0-9.eE+-]+)"),
        ("same_top1_pct", r"Same\s+top\s+p\s*:\s*([\d.]+)"),
    ]:
        m = re.search(pat, text)
        if m:
            out[k] = float(m.group(1))
    return out


def main():
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    out_path = f"{RES_DIR}/exp_i_frontier_70b_235b.json"
    out = {
        "vm_tag": "hs-frontier-m3",
        "hostname": os.uname().nodename,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "threads_default": threads,
        "lscpu": subprocess.check_output(["lscpu"], text=True),
        "meminfo_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3), 1),
        "part_i1_bench_70b": [],
        "part_i1_bench_235b": [],
        "part_i2_specdec": [],
        "part_i3_kld_70b": {},
    }
    json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync()

    LLAMA70_REPO = "bartowski/Llama-3.3-70B-Instruct-GGUF"
    LLAMA70_REV = "b6c5c9f176f3279204034e1d16d393105e95cb88"
    QWEN235_REPO = "unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF"
    QWEN235_REV = "437d6915c5c512869e4cf8b16b840bbe3fb172bc"

    # =========================================================================
    # PART I1-A + I3: Llama-3.3-70B-Instruct (IQ4_XS, Q4_K_M, Q6_K, Q8_0) + KLD
    # =========================================================================
    print("\n=== PART I1-A: Llama-3.3-70B-Instruct (70B Dense) ===", flush=True)
    wt2 = ensure_wikitext2()
    kld_base = "/data/results/llama70_q8_base.kld"

    # Keep Q4_K_M on disk for Part I2 specdec; clean up Q8_0/Q6_K/IQ4_XS after KLD+bench
    llama70_specs = [
        ("Q8_0",   "Llama-3.3-70B-Instruct-Q8_0"),
        ("Q6_K",   "Llama-3.3-70B-Instruct-Q6_K"),
        ("Q4_K_M", "Llama-3.3-70B-Instruct-Q4_K_M.gguf"),
        ("IQ4_XS", "Llama-3.3-70B-Instruct-IQ4_XS.gguf"),
    ]
    llama70_q4_path = None
    for qname, target in llama70_specs:
        first_p, all_ps, tot_b = ensure_sharded(LLAMA70_REPO, LLAMA70_REV, target)
        if qname == "Q4_K_M":
            llama70_q4_path = first_p
        # 1) llama-bench -r 3 at default threads (plus scaling sweep on Q4_K_M)
        t_list = sorted(set([4, 8, 16, 32, threads])) if qname == "Q4_K_M" else [threads]
        for t in t_list:
            rows, err = run_bench_cpu(first_p, threads=t, p=512, n=128, d=0, reps=3)
            pp = [r["avg_ts"] for r in rows if r["n_prompt"] == 512 and r["n_gen"] == 0] if rows else []
            tg = [r["avg_ts"] for r in rows if r["n_gen"] == 128 and r["n_prompt"] == 0] if rows else []
            print(f"[70B-BENCH] {qname:6s} t={t:2d} ({tot_b/1e9:.2f}GB): pp512={pp} tg128={tg}", flush=True)
            out["part_i1_bench_70b"].append({
                "model": "llama33_70b", "quant": qname, "size_gb": round(tot_b / 1e9, 2),
                "threads": t, "d": 0, "pp512_tps": pp[0] if pp else None, "tg128_tps": tg[0] if tg else None,
                "raw_rows": rows, "error": err
            })
        # KV depth sweep on Q4_K_M
        if qname == "Q4_K_M":
            for d in (512, 2048, 4096, 8192):
                rows, err = run_bench_cpu(first_p, threads=threads, p=0, n=64, d=d, reps=3)
                tg = [r["avg_ts"] for r in rows if r["n_gen"] == 64] if rows else []
                print(f"[70B-KV] Q4_K_M d={d:4d}: tg64={tg}", flush=True)
                out["part_i1_bench_70b"].append({
                    "model": "llama33_70b", "quant": "Q4_K_M", "threads": threads, "d": d,
                    "tg64_tps": tg[0] if tg else None, "error": err
                })
        # 2) WikiText-2 KLD (20 chunks x 512 = 10,240 tokens) vs Q8_0 reference
        t0 = time.perf_counter()
        if qname == "Q8_0":
            cmd = [PERP, "-m", first_p, "-f", wt2, "-t", str(threads), "-c", "512", "--chunks", "20",
                   "--kl-divergence-base", kld_base]
        else:
            cmd = [PERP, "-m", first_p, "-f", wt2, "-t", str(threads), "-c", "512", "--chunks", "20",
                   "--kl-divergence-base", kld_base, "--kl-divergence"]
        pr = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        parsed = parse_ppl(pr.stdout + "\n" + pr.stderr)
        parsed["wall_s"] = round(dt, 1)
        parsed["size_gb"] = round(tot_b / 1e9, 2)
        out["part_i3_kld_70b"][qname] = parsed
        print(f"[70B-KLD] {qname:6s} ({dt:.0f}s): {parsed}", flush=True)
        json.dump(out, open(out_path, "w"), indent=2)
        gcs_sync()
        if qname != "Q4_K_M":
            remove_files(all_ps)
    if os.path.exists(kld_base):
        os.remove(kld_base)

    # =========================================================================
    # PART I2-A: 2D Speculative Decoding Matrix on Llama-3.3-70B Q4_K_M + Qwen3-32B Q4_K_M
    # =========================================================================
    print("\n=== PART I2-A: 2D Speculative Decoding (Llama-3.3-70B Q4_K_M) ===", flush=True)
    # Autoregressive baseline (k=0) on 15 prompts
    base70 = run_spec_case(llama70_q4_path, None, threads, k_draft=0, n_gen=96)
    out["part_i2_specdec"].append({"target": "llama33_70b_q4km", "draft": "none_baseline", **base70})
    print(f"[SPEC-70B] baseline: mean_tps={base70['mean_tps']}", flush=True)
    json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync()

    llama_drafts = [
        ("llama32_1b_q8", "bartowski/Llama-3.2-1B-Instruct-GGUF", "067b946cf014b7c697f3654f621d577a3e3afd1c", "Llama-3.2-1B-Instruct-Q8_0.gguf"),
        ("llama32_3b_q4km", "bartowski/Llama-3.2-3B-Instruct-GGUF", "5ab33fa94d1d04e903623ae72c95d1696f09f9e8", "Llama-3.2-3B-Instruct-Q4_K_M.gguf"),
        ("llama31_8b_q4km", "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "bf5b95e96dac0462e2a09145ec66cae9a3f12067", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
    ]
    for dname, drepo, drev, dfn in llama_drafts:
        dp, dps, _ = ensure_sharded(drepo, drev, dfn)
        for k in (4, 8, 16):
            res = run_spec_case(llama70_q4_path, dp, threads, k_draft=k, n_gen=96)
            speedup = round(res["mean_tps"] / base70["mean_tps"], 3) if res["mean_tps"] and base70["mean_tps"] else None
            res["speedup_vs_base"] = speedup
            out["part_i2_specdec"].append({"target": "llama33_70b_q4km", "draft": dname, **res})
            print(f"[SPEC-70B] draft={dname:15s} k={k:2d}: accept={res['mean_accept_pct']}% tps={res['mean_tps']} speedup={speedup}x", flush=True)
            json.dump(out, open(out_path, "w"), indent=2)
            gcs_sync()
        remove_files(dps)
    remove_files([llama70_q4_path])

    print("\n=== PART I2-B: 2D Speculative Decoding (Qwen3-32B Q4_K_M) ===", flush=True)
    q32_p, q32_ps, _ = ensure_sharded("Qwen/Qwen3-32B-GGUF", "938a7432affaec9157f883a87164e2646ae17555", "Qwen3-32B-Q4_K_M.gguf")
    base32 = run_spec_case(q32_p, None, threads, k_draft=0, n_gen=96)
    out["part_i2_specdec"].append({"target": "qwen3_32b_q4km", "draft": "none_baseline", **base32})
    print(f"[SPEC-32B] baseline: mean_tps={base32['mean_tps']}", flush=True)
    json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync()

    qwen_drafts = [
        ("qwen3_0.6b_q8", "Qwen/Qwen3-0.6B-GGUF", "23749fefcc72300e3a2ad315e1317431b06b590a", "Qwen3-0.6B-Q8_0.gguf"),
        ("qwen3_1.7b_q8", "Qwen/Qwen3-1.7B-GGUF", "90862c4b9d2787eaed51d12237eafdfe7c5f6077", "Qwen3-1.7B-Q8_0.gguf"),
        ("qwen3_4b_q4km", "Qwen/Qwen3-4B-GGUF", "bc640142c66e1fdd12af0bd68f40445458f3869b", "Qwen3-4B-Q4_K_M.gguf"),
        ("qwen3_8b_q4km", "Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974", "Qwen3-8B-Q4_K_M.gguf"),
    ]
    qwen_draft_paths = {}
    for dname, drepo, drev, dfn in qwen_drafts:
        dp, dps, _ = ensure_sharded(drepo, drev, dfn)
        qwen_draft_paths[dname] = (dp, dps)
        for k in (4, 8, 16):
            res = run_spec_case(q32_p, dp, threads, k_draft=k, n_gen=96)
            speedup = round(res["mean_tps"] / base32["mean_tps"], 3) if res["mean_tps"] and base32["mean_tps"] else None
            res["speedup_vs_base"] = speedup
            out["part_i2_specdec"].append({"target": "qwen3_32b_q4km", "draft": dname, **res})
            print(f"[SPEC-32B] draft={dname:15s} k={k:2d}: accept={res['mean_accept_pct']}% tps={res['mean_tps']} speedup={speedup}x", flush=True)
            json.dump(out, open(out_path, "w"), indent=2)
            gcs_sync()
    remove_files(q32_ps)

    # =========================================================================
    # PART I1-B + I2-C: Qwen3-235B-A22B-Instruct-2507 (235B Frontier MoE!)
    # =========================================================================
    print("\n=== PART I1-B: Qwen3-235B-A22B-Instruct-2507 (235B MoE, 22B Active) ===", flush=True)
    for qname in ("Q4_K_M", "IQ4_XS", "Q6_K"):
        first_p, all_ps, tot_b = ensure_sharded(QWEN235_REPO, QWEN235_REV, qname)
        t_list = sorted(set([8, 16, 32, threads])) if qname == "Q4_K_M" else [threads]
        for t in t_list:
            rows, err = run_bench_cpu(first_p, threads=t, p=512, n=128, d=0, reps=3)
            pp = [r["avg_ts"] for r in rows if r["n_prompt"] == 512 and r["n_gen"] == 0] if rows else []
            tg = [r["avg_ts"] for r in rows if r["n_gen"] == 128 and r["n_prompt"] == 0] if rows else []
            print(f"[235B-BENCH] {qname:6s} t={t:2d} ({tot_b/1e9:.2f}GB): pp512={pp} tg128={tg}", flush=True)
            out["part_i1_bench_235b"].append({
                "model": "qwen3_235b_a22b", "quant": qname, "size_gb": round(tot_b / 1e9, 2),
                "threads": t, "d": 0, "pp512_tps": pp[0] if pp else None, "tg128_tps": tg[0] if tg else None,
                "raw_rows": rows, "error": err
            })
        if qname == "Q4_K_M":
            for d in (512, 2048, 4096, 8192):
                rows, err = run_bench_cpu(first_p, threads=threads, p=0, n=64, d=d, reps=3)
                tg = [r["avg_ts"] for r in rows if r["n_gen"] == 64] if rows else []
                print(f"[235B-KV] Q4_K_M d={d:4d}: tg64={tg}", flush=True)
                out["part_i1_bench_235b"].append({
                    "model": "qwen3_235b_a22b", "quant": "Q4_K_M", "threads": threads, "d": d,
                    "tg64_tps": tg[0] if tg else None, "error": err
                })
            # Speculative decoding on 235B MoE (9 prompts = 3 per category, n=64)
            sub_prompts = SPEC_PROMPTS[0:3] + SPEC_PROMPTS[5:8] + SPEC_PROMPTS[10:13]
            base235 = run_spec_case(first_p, None, threads, k_draft=0, n_gen=64, prompts=sub_prompts)
            out["part_i2_specdec"].append({"target": "qwen3_235b_q4km", "draft": "none_baseline", **base235})
            print(f"[SPEC-235B] baseline: mean_tps={base235['mean_tps']}", flush=True)
            for dname in ("qwen3_0.6b_q8", "qwen3_1.7b_q8", "qwen3_4b_q4km"):
                dp, _ = qwen_draft_paths[dname]
                for k in (4, 8):
                    res = run_spec_case(first_p, dp, threads, k_draft=k, n_gen=64, prompts=sub_prompts)
                    speedup = round(res["mean_tps"] / base235["mean_tps"], 3) if res["mean_tps"] and base235["mean_tps"] else None
                    res["speedup_vs_base"] = speedup
                    out["part_i2_specdec"].append({"target": "qwen3_235b_q4km", "draft": dname, **res})
                    print(f"[SPEC-235B] draft={dname:15s} k={k:2d}: accept={res['mean_accept_pct']}% tps={res['mean_tps']} speedup={speedup}x", flush=True)
                    json.dump(out, open(out_path, "w"), indent=2)
                    gcs_sync()
        json.dump(out, open(out_path, "w"), indent=2)
        gcs_sync()
        remove_files(all_ps)

    print(f"=== PILLAR I COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
