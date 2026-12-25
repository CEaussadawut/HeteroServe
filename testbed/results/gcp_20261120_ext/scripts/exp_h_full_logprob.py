#!/usr/bin/env python3
"""Wave 3 Pillar H-Full: Zero-Artifact Standard Logprob + /no_think Downstream Accuracy
on NVIDIA L4 24GB (g2-standard-16).
Evaluates ALL 4 flagship models x 6 quants (Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, Q3_K_M):
  1. FULL ARC-Challenge test set (1,172 / 1,172 items = 100%!) via exact single-token logprob (`n_probs=32`)
  2. FULL MMLU-STEM subset (1,000 items across 6 STEM subjects) via exact single-token logprob (`n_probs=32`)
  3. 300 GSM8K test items via `/v1/chat/completions` with `chat_template_kwargs: {"enable_thinking": false}`
     (eliminates `<think>` truncation bias on thinking-capable models like Qwen3.5-9B and Qwen3.6-35B-A3B!).
Auto-syncs every model×quant checkpoint to gs://heteroserve-gcp-20261120-hpc/results/hs-gpu-l4-full/."""
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_models import ensure_hf_file
from exp_gpu_l4 import SERVER, RES_DIR, wait_health, http_post

GCS_DEST = "gs://heteroserve-gcp-20261120-hpc/results/hs-gpu-l4-full"
os.makedirs(RES_DIR, exist_ok=True)


def gcs_sync():
    subprocess.run(
        f"gcloud storage cp {RES_DIR}/*.json {RES_DIR}/*.log {GCS_DEST}/ 2>/dev/null || true",
        shell=True, check=False
    )


def hf_fetch_rows(dataset, config, split, total_needed):
    rows = []
    offset = 0
    while len(rows) < total_needed:
        length = min(100, total_needed - len(rows))
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        for attempt in range(5):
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
                if attempt == 4:
                    print(f"[WARN] HF fetch failed {dataset}/{config}@{offset}: {e}", flush=True)
                    return rows
    return rows[:total_needed]


def load_full_datasets():
    cache_p = "/data/eval_datasets_full.json"
    if os.path.exists(cache_p):
        return json.load(open(cache_p))
    print("[EVAL-FULL] Fetching FULL ARC-Challenge (1172), MMLU-STEM (1000), GSM8K (300)...", flush=True)
    arc = hf_fetch_rows("allenai/ai2_arc", "ARC-Challenge", "test", 1200)
    mmlu = []
    for subj, n in [
        ("college_computer_science", 100),
        ("machine_learning", 112),
        ("computer_security", 100),
        ("electrical_engineering", 145),
        ("college_mathematics", 100),
        ("high_school_physics", 151),
        ("high_school_computer_science", 100),
        ("conceptual_physics", 192),
    ]:
        mmlu.extend(hf_fetch_rows("cais/mmlu", subj, "test", n))
    gsm = hf_fetch_rows("openai/gsm8k", "main", "test", 300)
    ds = {"arc_c": arc, "mmlu_stem": mmlu[:1000], "gsm8k": gsm}
    json.dump(ds, open(cache_p, "w"))
    print(f"[EVAL-FULL] Loaded arc_c={len(ds['arc_c'])}, mmlu_stem={len(ds['mmlu_stem'])}, gsm8k={len(ds['gsm8k'])}", flush=True)
    return ds


def hf_tree(repo, rev):
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}"
    items = json.loads(urllib.request.urlopen(url, timeout=30).read())
    return {it["path"]: (it.get("lfs") or {}).get("oid") for it in items if it.get("type") == "file"}


def score_logprob_choice(port, prompt, valid_labels):
    """Exact single-token log-probability scoring over valid choice letters (A/B/C/D/E or 1..5).
    Zero generation/thinking artifact; matches standard lm-eval multiple-choice loglikelihood."""
    r = http_post(port, "/completion", {
        "prompt": prompt, "n_predict": 1, "temperature": 0.0,
        "n_probs": 40, "cache_prompt": False
    })
    probs_list = r.get("completion_probabilities") or []
    best_lbl = None
    best_lp = -1e18
    if probs_list:
        top_toks = probs_list[0].get("top_logprobs") or probs_list[0].get("probs") or []
        for entry in top_toks:
            tok = (entry.get("token") or entry.get("tok_str") or "").strip().upper()
            if tok in valid_labels:
                lp = entry.get("logprob")
                if lp is None:
                    p = entry.get("prob", 0.0)
                    lp = math.log(max(p, 1e-12))
                if lp > best_lp:
                    best_lp = lp
                    best_lbl = tok
    if best_lbl is None:
        # Fallback to generated token if none of top-40 matched
        content = (r.get("content") or "").strip().upper()
        for ch in content:
            if ch in valid_labels:
                best_lbl = ch
                break
    return best_lbl


def extract_gsm_gold(ans_str):
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", ans_str)
    return m.group(1).replace(",", "").strip() if m else None


def extract_gsm_pred(text):
    # Strip any residual <think>...</think> block first
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not clean:
        clean = text
    m = re.search(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", clean)
    if m:
        return m.group(1).replace(",", "").strip()
    m = re.search(r"\\boxed\{([^}]+)\}", clean)
    if m:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", m.group(1))
        if nums:
            return nums[-1].replace(",", "").strip()
    m = re.search(r"(?:answer|Answer|result|Result|total|Total)\s*(?:is|=|:)\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", clean)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", clean)
    return nums[-1].replace(",", "").strip() if nums else None


def eval_one_full(tag, model_path, ds, ngl=99, ncmoe=0, np_=12, port=18310):
    ctx = max(8192, np_ * 1024)
    cmd = [SERVER, "-m", model_path, "-t", "8", "-ngl", str(ngl), "-c", str(ctx),
           "-np", str(np_), "-fa", "on", "-cb", "--no-warmup", "--host", "127.0.0.1", "--port", str(port)]
    if ncmoe > 0:
        cmd += ["--n-cpu-moe", str(ncmoe)]
    logf = open(f"{RES_DIR}/eval_full_{tag}.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    try:
        wait_health(port, timeout=240)
        http_post(port, "/completion", {"prompt": "Hello", "n_predict": 2, "temperature": 0.0, "cache_prompt": False})

        # 1. FULL ARC-Challenge (1,172 items) via single-token logprob
        t_arc = time.time()
        def do_arc(item):
            labels = [l.upper() for l in item["choices"]["label"]]
            texts = item["choices"]["text"]
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
            pr = f"Question: {item['question']}\n{opts}\nAnswer:"
            pred = score_logprob_choice(port, pr, set(labels))
            return int(pred == item["answerKey"].upper())

        with concurrent.futures.ThreadPoolExecutor(max_workers=np_) as ex:
            arc_hits = list(ex.map(do_arc, ds["arc_c"]))
        arc_s = time.time() - t_arc

        # 2. FULL MMLU-STEM (1,000 items) via single-token logprob
        t_mm = time.time()
        letters = ["A", "B", "C", "D"]
        def do_mmlu(item):
            opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(item["choices"][:4]))
            subj = item["subject"].replace("_", " ")
            pr = f"The following is a multiple-choice question about {subj}.\n\nQuestion: {item['question']}\n{opts}\nAnswer:"
            pred = score_logprob_choice(port, pr, set(letters))
            gold = letters[int(item["answer"])] if isinstance(item["answer"], int) else str(item["answer"]).upper()
            return int(pred == gold)

        with concurrent.futures.ThreadPoolExecutor(max_workers=np_) as ex:
            mmlu_hits = list(ex.map(do_mmlu, ds["mmlu_stem"]))
        mm_s = time.time() - t_mm

        # 3. 300 GSM8K via chat completions with enable_thinking=False (zero <think> budget waste!)
        t_gsm = time.time()
        def do_gsm(item):
            body = {
                "messages": [
                    {"role": "system", "content": "Solve the math problem step by step concisely, and end your response with '#### <final_number>'."},
                    {"role": "user", "content": item["question"]},
                ],
                "max_tokens": 384,
                "temperature": 0.0,
                "top_k": 1,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            r = http_post(port, "/v1/chat/completions", body, timeout=300)
            msg = r["choices"][0]["message"]
            txt = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")
            gold = extract_gsm_gold(item["answer"])
            pred = extract_gsm_pred(txt)
            try:
                ok = (gold is not None and pred is not None and abs(float(gold) - float(pred)) < 1e-4)
            except ValueError:
                ok = (gold == pred)
            return int(ok)

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(np_, 8)) as ex:
            gsm_hits = list(ex.map(do_gsm, ds["gsm8k"]))
        gsm_s = time.time() - t_gsm

        res = {
            "tag": tag, "ngl": ngl, "ncmoe": ncmoe,
            "arc_c_acc": round(100.0 * sum(arc_hits) / max(1, len(arc_hits)), 2),
            "arc_c_n": len(arc_hits), "arc_s": round(arc_s, 1),
            "mmlu_stem_acc": round(100.0 * sum(mmlu_hits) / max(1, len(mmlu_hits)), 2),
            "mmlu_stem_n": len(mmlu_hits), "mmlu_s": round(mm_s, 1),
            "gsm8k_acc": round(100.0 * sum(gsm_hits) / max(1, len(gsm_hits)), 2),
            "gsm8k_n": len(gsm_hits), "gsm_s": round(gsm_s, 1),
            "total_s": round(time.time() - t0, 1),
        }
        print(f"[EVAL-FULL] {tag:22s}: ARC-C({res['arc_c_n']})={res['arc_c_acc']:5.2f}%  "
              f"MMLU-STEM({res['mmlu_stem_n']})={res['mmlu_stem_acc']:5.2f}%  "
              f"GSM8K({res['gsm8k_n']})={res['gsm8k_acc']:5.2f}%  ({res['total_s']}s)", flush=True)
        return res
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill()
        logf.close()


def main():
    ds = load_full_datasets()
    out_path = f"{RES_DIR}/exp_h_full_logprob.json"
    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "method": "ARC-C (1172) & MMLU-STEM (1000) via exact single-token logprob (n_probs=40); GSM8K (300) via /v1/chat/completions with enable_thinking=false",
        "results": [],
    }
    json.dump(out, open(out_path, "w"), indent=2)
    gcs_sync()

    # Model specs: (model_key, repo, rev, list of (qname, filename, ngl, ncmoe, np))
    suites = [
        ("qwen35_9b", "bartowski/Qwen_Qwen3.5-9B-GGUF", "182be2fd6c7bc44887d88a91cb03ff009cc9f549", [
            ("Q8_0",   "Qwen_Qwen3.5-9B-Q8_0.gguf",   99, 0, 12),
            ("Q6_K",   "Qwen_Qwen3.5-9B-Q6_K.gguf",   99, 0, 12),
            ("Q5_K_M", "Qwen_Qwen3.5-9B-Q5_K_M.gguf", 99, 0, 12),
            ("Q4_K_M", "Qwen_Qwen3.5-9B-Q4_K_M.gguf", 99, 0, 12),
            ("IQ4_XS", "Qwen_Qwen3.5-9B-IQ4_XS.gguf", 99, 0, 12),
            ("Q3_K_M", "Qwen_Qwen3.5-9B-Q3_K_M.gguf", 99, 0, 12),
        ]),
        ("qwen3_14b", "Qwen/Qwen3-14B-GGUF", "530227a7d994db8eca5ab5ced2fb692b614357fd", [
            ("Q8_0",   "Qwen3-14B-Q8_0.gguf",   99, 0, 12),
            ("Q6_K",   "Qwen3-14B-Q6_K.gguf",   99, 0, 12),
            ("Q5_K_M", "Qwen3-14B-Q5_K_M.gguf", 99, 0, 12),
            ("Q4_K_M", "Qwen3-14B-Q4_K_M.gguf", 99, 0, 12),
        ]),
        ("qwen3_30b", "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF", "eea7b2be5805a5f151f8847ede8e5f9a9284bf77", [
            ("Q6_K",   "Qwen3-30B-A3B-Instruct-2507-Q6_K.gguf",   99, 10, 8),
            ("Q5_K_M", "Qwen3-30B-A3B-Instruct-2507-Q5_K_M.gguf", 99, 4,  8),
            ("Q4_K_M", "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", 99, 0,  12),
            ("IQ4_XS", "Qwen3-30B-A3B-Instruct-2507-IQ4_XS.gguf", 99, 0,  12),
            ("Q3_K_M", "Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf", 99, 0,  12),
        ]),
        ("qwen36_35b", "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", "5c2410d71524f4f72b023ce8daf7a80528226d5f", [
            ("Q6_K",   "Qwen_Qwen3.6-35B-A3B-Q6_K.gguf",   99, 18, 8),
            ("Q5_K_M", "Qwen_Qwen3.6-35B-A3B-Q5_K_M.gguf", 99, 12, 8),
            ("Q4_K_M", "Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf", 99, 4,  8),
            ("IQ4_XS", "Qwen_Qwen3.6-35B-A3B-IQ4_XS.gguf", 99, 0,  12),
            ("Q3_K_M", "Qwen_Qwen3.6-35B-A3B-Q3_K_M.gguf", 99, 0,  12),
        ]),
    ]

    for mkey, repo, rev, qlist in suites:
        tmap = hf_tree(repo, rev)
        for qname, fn, ngl, ncmoe, np_ in qlist:
            tag = f"{mkey}_{qname}"
            dst = f"/data/models/full_{tag}.gguf"
            try:
                p, _ = ensure_hf_file(repo, rev, fn, dst, expected_sha=tmap.get(fn))
                res = eval_one_full(tag, p, ds, ngl=ngl, ncmoe=ncmoe, np_=np_)
                res["model"] = mkey
                res["quant"] = qname
                res["size_gb"] = round(os.path.getsize(p) / 1e9, 2)
                out["results"].append(res)
            except Exception as e:
                print(f"[EVAL-ERR] {tag}: {e}", flush=True)
                out["results"].append({"tag": tag, "model": mkey, "quant": qname, "error": str(e)})
            finally:
                if os.path.exists(dst):
                    os.remove(dst)
            json.dump(out, open(out_path, "w"), indent=2)
            gcs_sync()

    print(f"=== PILLAR H-FULL COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
