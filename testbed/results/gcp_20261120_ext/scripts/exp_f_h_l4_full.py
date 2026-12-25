#!/usr/bin/env python3
"""Wave 1 Pillar F1 + K-GPU + H on hs-gpu-l4 (g2-standard-16, 1x NVIDIA L4 24GB VRAM, 64GB RAM).
Auto-syncs every checkpoint to gs://heteroserve-gcp-20261120-hpc/results/hs-gpu-l4/."""
import concurrent.futures
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_models import ensure_hf_file
from exp_gpu_l4 import (
    BENCH, SERVER, RES_DIR, PROMPTS, GpuPowerSampler,
    get_model, run_bench, wait_health, http_post, run_concurrency_gpu
)

GCS_DEST = "gs://heteroserve-gcp-20261120-hpc/results/hs-gpu-l4"


def gcs_sync():
    subprocess.run(["gcloud", "storage", "cp", "-r", f"{RES_DIR}/*", f"{GCS_DEST}/"],
                   shell=False, check=False, capture_output=True)
    # Fallback via bash glob since gcloud storage cp needs expanded globs or dir
    subprocess.run(f"gcloud storage cp -r {RES_DIR}/*.json {RES_DIR}/*.txt {GCS_DEST}/ 2>/dev/null || true",
                   shell=True, check=False)


def hf_fetch_rows(dataset, config, split, total_needed):
    rows = []
    offset = 0
    while len(rows) < total_needed:
        length = min(100, total_needed - len(rows))
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "HeteroServe/1.0"})
                data = json.loads(urllib.request.urlopen(req, timeout=30).read())
                batch = [x["row"] for x in data.get("rows", [])]
                if not batch:
                    return rows
                rows.extend(batch)
                offset += len(batch)
                break
            except Exception as e:
                time.sleep(2 * (attempt + 1))
                if attempt == 3:
                    print(f"[WARN] HF fetch failed {dataset}/{config}@{offset}: {e}", flush=True)
                    return rows
    return rows[:total_needed]


def load_eval_datasets():
    cache_p = "/data/eval_datasets.json"
    if os.path.exists(cache_p):
        return json.load(open(cache_p))
    print("[EVAL] Fetching GSM8K (150), ARC-Challenge (250), MMLU-STEM (250) from HF datasets-server...", flush=True)
    gsm = hf_fetch_rows("openai/gsm8k", "main", "test", 150)
    arc = hf_fetch_rows("allenai/ai2_arc", "ARC-Challenge", "test", 250)
    mmlu = []
    for subj, n in [("college_computer_science", 80), ("machine_learning", 70), ("computer_security", 50), ("electrical_engineering", 50)]:
        mmlu.extend(hf_fetch_rows("cais/mmlu", subj, "test", n))
    ds = {"gsm8k": gsm, "arc_c": arc, "mmlu_stem": mmlu}
    json.dump(ds, open(cache_p, "w"))
    print(f"[EVAL] Loaded gsm8k={len(gsm)}, arc_c={len(arc)}, mmlu_stem={len(mmlu)}", flush=True)
    return ds


def extract_gsm_gold(ans_str):
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", ans_str)
    return m.group(1).replace(",", "").strip() if m else None


def extract_gsm_pred(text):
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    m = re.search(r"(?:answer|Answer|result|Result|total|Total)\s*(?:is|=|:)\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def extract_mc_pred(text, valid_letters):
    # Look for explicit Answer: X or standalone letter at start/end
    m = re.search(r"(?:Answer|answer)\s*[:\-]?\s*\(?([A-E1-5])\)?", text)
    if m and m.group(1).upper() in valid_letters:
        return m.group(1).upper()
    m = re.match(r"^\s*\(?([A-E1-5])\)?[\.\s\)\n:]", text)
    if m and m.group(1).upper() in valid_letters:
        return m.group(1).upper()
    for ch in text.upper():
        if ch in valid_letters:
            return ch
    return None


def eval_model_downstream(tag, model_path, ds, ngl=99, ncmoe=0, np_=8, port=18210):
    ctx = max(4096, np_ * 1024)
    cmd = [SERVER, "-m", model_path, "-t", "8", "-ngl", str(ngl), "-c", str(ctx),
           "-np", str(np_), "-fa", "on", "-cb", "--no-warmup", "--host", "127.0.0.1", "--port", str(port)]
    if ncmoe > 0:
        cmd += ["--n-cpu-moe", str(ncmoe)]
    logf = open(f"{RES_DIR}/eval_srv_{tag}.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    try:
        wait_health(port, timeout=240)
        http_post(port, "/completion", {"prompt": "Hello", "n_predict": 4, "temperature": 0.0, "top_k": 1, "cache_prompt": False})

        # 1. ARC-Challenge (250)
        def score_arc(item):
            labels = item["choices"]["label"]
            texts = item["choices"]["text"]
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
            pr = f"Answer the multiple-choice science question with ONLY the single letter ({'/'.join(labels)}).\n\nQuestion: {item['question']}\n{opts}\nAnswer:"
            r = http_post(port, "/completion", {"prompt": pr, "n_predict": 8, "temperature": 0.0, "top_k": 1, "cache_prompt": False})
            pred = extract_mc_pred(r.get("content", ""), set(l.upper() for l in labels))
            return int(pred == item["answerKey"].upper())

        with concurrent.futures.ThreadPoolExecutor(max_workers=np_) as ex:
            arc_hits = list(ex.map(score_arc, ds["arc_c"]))

        # 2. MMLU-STEM (250)
        letters = ["A", "B", "C", "D"]
        def score_mmlu(item):
            opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(item["choices"][:4]))
            pr = f"Answer the following {item['subject'].replace('_',' ')} multiple-choice question with ONLY the single letter (A, B, C, or D).\n\nQuestion: {item['question']}\n{opts}\nAnswer:"
            r = http_post(port, "/completion", {"prompt": pr, "n_predict": 8, "temperature": 0.0, "top_k": 1, "cache_prompt": False})
            pred = extract_mc_pred(r.get("content", ""), set(letters))
            gold = letters[int(item["answer"])] if isinstance(item["answer"], int) else str(item["answer"]).upper()
            return int(pred == gold)

        with concurrent.futures.ThreadPoolExecutor(max_workers=np_) as ex:
            mmlu_hits = list(ex.map(score_mmlu, ds["mmlu_stem"]))

        # 3. GSM8K (150, CoT <= 320 tokens)
        def score_gsm(item):
            pr = (
                "Solve the math problem step by step concisely, and end with '#### <number>'.\n\n"
                f"Question: {item['question']}\nSolution:"
            )
            r = http_post(port, "/completion", {"prompt": pr, "n_predict": 320, "temperature": 0.0, "top_k": 1, "cache_prompt": False})
            gold = extract_gsm_gold(item["answer"])
            pred = extract_gsm_pred(r.get("content", ""))
            try:
                ok = (gold is not None and pred is not None and abs(float(gold) - float(pred)) < 1e-4)
            except ValueError:
                ok = (gold == pred)
            return int(ok)

        with concurrent.futures.ThreadPoolExecutor(max_workers=np_) as ex:
            gsm_hits = list(ex.map(score_gsm, ds["gsm8k"]))

        res = {
            "tag": tag, "ngl": ngl, "ncmoe": ncmoe, "elapsed_s": round(time.time() - t0, 1),
            "arc_c_acc": round(100.0 * sum(arc_hits) / max(1, len(arc_hits)), 2),
            "arc_c_n": len(arc_hits),
            "mmlu_stem_acc": round(100.0 * sum(mmlu_hits) / max(1, len(mmlu_hits)), 2),
            "mmlu_stem_n": len(mmlu_hits),
            "gsm8k_acc": round(100.0 * sum(gsm_hits) / max(1, len(gsm_hits)), 2),
            "gsm8k_n": len(gsm_hits),
        }
        print(f"[EVAL] {tag:24s}: GSM8K={res['gsm8k_acc']:5.2f}%  ARC-C={res['arc_c_acc']:5.2f}%  MMLU-STEM={res['mmlu_stem_acc']:5.2f}%  ({res['elapsed_s']}s)", flush=True)
        return res
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill()
        logf.close()


def run_poisson_trace(tag, model_path, lambdas, ngl=99, ncmoe=0, n_reqs=80, port=18220):
    """Pillar K-GPU: Dynamic Poisson arrival trace with heterogeneous prompt/output lengths."""
    cmd = [SERVER, "-m", model_path, "-t", "8", "-ngl", str(ngl), "-c", "16384",
           "-np", "16", "-fa", "on", "-cb", "--no-warmup", "--host", "127.0.0.1", "--port", str(port)]
    if ncmoe > 0:
        cmd += ["--n-cpu-moe", str(ncmoe)]
    logf = open(f"{RES_DIR}/poisson_srv_{tag}.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    out = {}
    try:
        wait_health(port, timeout=240)
        http_post(port, "/completion", {"prompt": PROMPTS[0], "n_predict": 8, "temperature": 0.0, "top_k": 1, "cache_prompt": False})
        # Build deterministic heterogeneous workload (prompt 128..1536 chars x n_gen 32..192)
        rng = random.Random(20261120)
        base_txt = " ".join(PROMPTS) + " "
        reqs = []
        for i in range(n_reqs):
            reps = rng.choice([1, 2, 4, 6])
            n_gen = rng.choice([32, 64, 128, 192])
            pr = (base_txt * reps)[:reps * 450] + f" [Req {i}] Summarise concisely:"
            reqs.append((pr, n_gen))

        for lam in lambdas:
            rng_arr = random.Random(int(lam * 1000) + 42)
            # Generate Poisson arrival offsets
            t_cur = 0.0
            arrivals = []
            for _ in range(n_reqs):
                t_cur += rng_arr.expovariate(lam)
                arrivals.append(t_cur)
            sampler = GpuPowerSampler()
            sampler.start()
            t0 = time.perf_counter()
            results = []

            def send_one(idx):
                wait_t = arrivals[idx] - (time.perf_counter() - t0)
                if wait_t > 0:
                    time.sleep(wait_t)
                ts = time.perf_counter()
                pr, ng = reqs[idx]
                r = http_post(port, "/completion", {"prompt": pr, "n_predict": ng, "temperature": 0.0, "top_k": 1, "ignore_eos": True, "cache_prompt": False})
                e2e_s = time.perf_counter() - ts
                tm = r.get("timings", {})
                return {
                    "e2e_s": e2e_s, "n_gen": ng,
                    "ttft_ms": tm.get("prompt_ms", 0.0),
                    "tpot_ms": tm.get("predicted_per_token_ms", 0.0),
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
                results = list(ex.map(send_one, range(n_reqs)))
            wall_s = time.perf_counter() - t0
            pwr = sampler.stop()
            tot_toks = sum(r["n_gen"] for r in results)
            ttfts = sorted(r["ttft_ms"] for r in results)
            tpots = sorted(r["tpot_ms"] for r in results)
            e2es = sorted(r["e2e_s"] for r in results)
            slo_ok = sum(1 for r in results if r["ttft_ms"] <= 2000.0 and r["tpot_ms"] <= 100.0)
            entry = {
                "lambda_rps": lam, "n_reqs": n_reqs, "wall_s": round(wall_s, 2),
                "agg_tok_s": round(tot_toks / wall_s, 2),
                "ttft_p50_ms": round(ttfts[len(ttfts)//2], 1),
                "ttft_p95_ms": round(ttfts[int(0.95*(len(ttfts)-1))], 1),
                "ttft_p99_ms": round(ttfts[int(0.99*(len(ttfts)-1))], 1),
                "tpot_p50_ms": round(tpots[len(tpots)//2], 2),
                "tpot_p95_ms": round(tpots[int(0.95*(len(tpots)-1))], 2),
                "e2e_p95_s": round(e2es[int(0.95*(len(e2es)-1))], 2),
                "slo_goodput_pct": round(100.0 * slo_ok / n_reqs, 1),
                "nvml_gpu_j_per_tok": round((pwr.get("mean_gpu_w", 0.0) * wall_s) / max(1, tot_toks), 3),
                "nvml": pwr,
            }
            out[str(lam)] = entry
            print(f"[POISSON-L4] {tag} lam={lam} req/s: agg={entry['agg_tok_s']} tok/s, TTFT p50/p95={entry['ttft_p50_ms']}/{entry['ttft_p95_ms']}ms, TPOT p50/p95={entry['tpot_p50_ms']}/{entry['tpot_p95_ms']}ms, goodput={entry['slo_goodput_pct']}%, gpu_J/tok={entry['nvml_gpu_j_per_tok']}", flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill()
        logf.close()
    return out


def main():
    out_path = f"{RES_DIR}/exp_f_h_k_l4.json"
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit", "--format=csv,noheader"], text=True
    ).strip()
    idle_w = float(subprocess.check_output(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True).strip())
    out = {"gpu_info": gpu_info, "idle_nvml_gpu_w": idle_w, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "stage1_l4_bench": {}, "stage1_depth": {}, "stage1_concurrency": {},
           "stage2_poisson": {}, "stage3_downstream_eval": []}
    print(f"[L4-FULL] {gpu_info} | idle={idle_w}W", flush=True)

    # ===== STAGE 1: Complete L4 Baseline (VRAM + VRAM-Overflow Hybrid + Depth + Concurrency/NVML) =====
    core_keys = ["qwen35_9b_q4km", "qwen3_30b_q4km", "qwen3_30b_q6k", "qwen36_35b_q4km", "qwen36_35b_q6k", "qwen3_32b_q6k"]
    paths = {}
    for mk in core_keys:
        paths[mk], _ = get_model(mk)

    for tag, mk, ngl, ncmoe in [
        ("qwen36_35b_q6k_ncmoe18", "qwen36_35b_q6k", 99, 18),
        ("qwen36_35b_q6k_ncmoe22", "qwen36_35b_q6k", 99, 22),
        ("qwen36_35b_q6k_ngl26",   "qwen36_35b_q6k", 26, 0),
        ("qwen3_32b_q6k_ngl48",    "qwen3_32b_q6k",  48, 0),
        ("qwen3_32b_q6k_ngl44",    "qwen3_32b_q6k",  44, 0),
    ]:
        b = run_bench(paths[mk], ngl=ngl, ncmoe=ncmoe, threads=8, reps=3)
        out["stage1_l4_bench"][tag] = b
        if b["rc"] == 0:
            pp = [r["avg_ts"] for r in b["rows"] if r["n_prompt"] == 512 and r["n_gen"] == 0]
            tg = [r["avg_ts"] for r in b["rows"] if r["n_gen"] == 128 and r["n_prompt"] == 0]
            print(f"[GPU-BENCH] {tag:26s}: pp512={pp[0] if pp else 0:7.1f}  tg128={tg[0] if tg else 0:6.2f}", flush=True)
        else:
            print(f"[GPU-BENCH] {tag:26s}: FAIL rc={b['rc']}", flush=True)
        json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync()

    # KV-depth sweep d=0..16384
    for mk in ("qwen35_9b_q4km", "qwen3_30b_q4km"):
        out["stage1_depth"][mk] = {}
        for d in (0, 512, 2048, 4096, 8192, 16384):
            b = run_bench(paths[mk], ngl=99, ncmoe=0, threads=8, p=0, n=64, d=d, reps=3)
            out["stage1_depth"][mk][str(d)] = b
            tg = [r["avg_ts"] for r in (b.get("rows") or []) if r["n_gen"] == 64]
            print(f"[GPU-DEPTH] {mk} d={d:5d}: tg64={tg}", flush=True)
        json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync()

    # Best hybrid configs
    def best_of(cands):
        bc, btg = None, -1.0
        for tag, ngl, ncmoe in cands:
            b = out["stage1_l4_bench"].get(tag, {})
            if b.get("rc") == 0:
                tgs = [r["avg_ts"] for r in b["rows"] if r["n_gen"] == 128 and r["n_prompt"] == 0]
                if tgs and tgs[0] > btg:
                    btg, bc = tgs[0], (ngl, ncmoe)
        return bc

    c35_6 = best_of([("qwen36_35b_q6k_ncmoe18", 99, 18), ("qwen36_35b_q6k_ncmoe22", 99, 22), ("qwen36_35b_q6k_ngl26", 26, 0)])
    c32 = best_of([("qwen3_32b_q6k_ngl48", 48, 0), ("qwen3_32b_q6k_ngl44", 44, 0)])

    conc_plan = [
        ("qwen35_9b_q4km_vram",  "qwen35_9b_q4km",  [1, 2, 4, 8, 16], 99, 0),
        ("qwen3_30b_q4km_vram",  "qwen3_30b_q4km",  [1, 2, 4, 8],     99, 0),
        ("qwen36_35b_q4km_vram", "qwen36_35b_q4km", [1, 2, 4, 8],     99, 0),
        ("qwen3_30b_q6k_hybrid", "qwen3_30b_q6k",   [1, 2, 4, 8],     99, 8),
    ]
    if c35_6:
        conc_plan.append(("qwen36_35b_q6k_hybrid", "qwen36_35b_q6k", [1, 2, 4, 8], c35_6[0], c35_6[1]))
    if c32:
        conc_plan.append(("qwen3_32b_q6k_hybrid", "qwen3_32b_q6k", [1, 2, 4], c32[0], c32[1]))

    for tag, mk, nps, ngl, ncmoe in conc_plan:
        out["stage1_concurrency"][tag] = run_concurrency_gpu(tag, paths[mk], nps, ngl=ngl, ncmoe=ncmoe, threads=8)
        json.dump(out, open(out_path, "w"), indent=2)
        gcs_sync()

    # ===== STAGE 2: Pillar K-GPU (Dynamic Poisson Arrival Trace on L4) =====
    out["stage2_poisson"]["qwen3_30b_q4km_vram"] = run_poisson_trace("qwen3_30b_q4km_vram", paths["qwen3_30b_q4km"], [0.25, 0.5, 1.0, 2.0], ngl=99, ncmoe=0, n_reqs=80)
    json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync()
    if c35_6:
        out["stage2_poisson"]["qwen36_35b_q6k_hybrid"] = run_poisson_trace("qwen36_35b_q6k_hybrid", paths["qwen36_35b_q6k"], [0.25, 0.5, 1.0], ngl=c35_6[0], ncmoe=c35_6[1], n_reqs=60)
        json.dump(out, open(out_path, "w"), indent=2)
        gcs_sync()

    # Free qwen3_32b_q6k before Stage 3 downloads extra quants
    if os.path.exists(paths["qwen3_32b_q6k"]):
        os.remove(paths["qwen3_32b_q6k"])

    # ===== STAGE 3: Pillar H (Real Downstream GSM8K + ARC-C + MMLU-STEM across Quantisations!) =====
    ds = load_eval_datasets()
    eval_suites = [
        ("qwen35_9b", "bartowski/Qwen_Qwen3.5-9B-GGUF", "182be2fd6c7bc44887d88a91cb03ff009cc9f549", [
            ("Q8_0",   "Qwen_Qwen3.5-9B-Q8_0.gguf",   99, 0),
            ("Q6_K",   "Qwen_Qwen3.5-9B-Q6_K.gguf",   99, 0),
            ("Q5_K_M", "Qwen_Qwen3.5-9B-Q5_K_M.gguf", 99, 0),
            ("Q4_K_M", "Qwen_Qwen3.5-9B-Q4_K_M.gguf", 99, 0),
            ("IQ4_XS", "Qwen_Qwen3.5-9B-IQ4_XS.gguf", 99, 0),
            ("Q3_K_M", "Qwen_Qwen3.5-9B-Q3_K_M.gguf", 99, 0),
        ]),
        ("qwen3_30b", "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF", "eea7b2be5805a5f151f8847ede8e5f9a9284bf77", [
            ("Q6_K",   "Qwen3-30B-A3B-Instruct-2507-Q6_K.gguf",   99, 8),
            ("Q5_K_M", "Qwen3-30B-A3B-Instruct-2507-Q5_K_M.gguf", 99, 4),
            ("Q4_K_M", "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", 99, 0),
            ("IQ4_XS", "Qwen3-30B-A3B-Instruct-2507-IQ4_XS.gguf", 99, 0),
            ("Q3_K_M", "Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf", 99, 0),
        ]),
        ("qwen36_35b", "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", "5c2410d71524f4f72b023ce8daf7a80528226d5f", [
            ("Q6_K",   "Qwen_Qwen3.6-35B-A3B-Q6_K.gguf",   c35_6[0] if c35_6 else 99, c35_6[1] if c35_6 else 18),
            ("Q5_K_M", "Qwen_Qwen3.6-35B-A3B-Q5_K_M.gguf", 99, 10),
            ("Q4_K_M", "Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf", 99, 0),
            ("IQ4_XS", "Qwen_Qwen3.6-35B-A3B-IQ4_XS.gguf", 99, 0),
            ("Q3_K_M", "Qwen_Qwen3.6-35B-A3B-Q3_K_M.gguf", 99, 0),
        ]),
    ]

    for mname, repo, rev, variants in eval_suites:
        # Query HF API for exact LFS sha256
        meta_url = f"https://huggingface.co/api/models/{repo}/tree/{rev}"
        items = json.loads(urllib.request.urlopen(meta_url, timeout=30).read())
        sha_map = {it["path"]: (it.get("lfs") or {}).get("oid") for it in items if it.get("type") == "file"}
        for q, fname, ngl, ncmoe in variants:
            tag = f"{mname}_{q}"
            epath = f"/data/models/eval_{tag}.gguf"
            # Reuse existing downloaded files if present
            reuse = {"qwen35_9b_Q4_K_M": paths["qwen35_9b_q4km"], "qwen3_30b_Q6_K": paths["qwen3_30b_q6k"],
                     "qwen3_30b_Q4_K_M": paths["qwen3_30b_q4km"], "qwen36_35b_Q6_K": paths["qwen36_35b_q6k"],
                     "qwen36_35b_Q4_K_M": paths["qwen36_35b_q4km"]}.get(tag)
            is_temp = False
            if reuse and os.path.exists(reuse):
                mp = reuse
            else:
                mp, _ = ensure_hf_file(repo, rev, fname, epath, expected_sha=sha_map.get(fname))
                is_temp = True
            try:
                eres = eval_model_downstream(tag, mp, ds, ngl=ngl, ncmoe=ncmoe, np_=8)
                eres["model"] = mname
                eres["quant"] = q
                eres["size_gb"] = round(os.path.getsize(mp) / 1e9, 2)
                out["stage3_downstream_eval"].append(eres)
                json.dump(out, open(out_path, "w"), indent=2)
                gcs_sync()
            except Exception as e:
                print(f"[EVAL-ERR] {tag}: {e}", flush=True)
                out["stage3_downstream_eval"].append({"tag": tag, "model": mname, "quant": q, "error": str(e)})
                json.dump(out, open(out_path, "w"), indent=2)
                gcs_sync()
            finally:
                if is_temp and os.path.exists(epath):
                    os.remove(epath)

    gcs_sync()
    print(f"=== ALL L4 STAGES (F1 + K-GPU + H) DONE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
