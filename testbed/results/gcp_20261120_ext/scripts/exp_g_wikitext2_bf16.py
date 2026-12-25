#!/usr/bin/env python3
"""Wave 1 Pillar G: TRUE BF16 Ground-Truth Reference Logits & Standard WikiText-2-raw (40 chunks = 20,480 tokens)
across all 5 HeteroServe models + IQ4_XS. Auto-syncs every quant checkpoint & raw log to GCS."""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_models import ensure_hf_file

PERP = "/opt/heteroserve/llama.cpp/build/bin/llama-perplexity"
RES_DIR = "/data/results"
KLD_DIR = "/data/kld"
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(KLD_DIR, exist_ok=True)


def gcs_sync(tag):
    subprocess.run(f"gcloud storage cp {RES_DIR}/*.json {RES_DIR}/*.log gs://heteroserve-gcp-20261120-hpc/results/{tag}/ 2>/dev/null || true",
                   shell=True, check=False)


def ensure_wikitext2():
    dst = "/data/wikitext-2-raw/wiki.test.raw"
    if os.path.exists(dst) and os.path.getsize(dst) > 500000:
        return dst
    zpath = "/data/wikitext-2-raw-v1.zip"
    url = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
    urllib.request.urlretrieve(url, zpath)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall("/data/")
    assert os.path.exists(dst), "wiki.test.raw missing after unzip"
    print(f"[WT2] Ready: {dst} ({os.path.getsize(dst)} bytes)", flush=True)
    return dst


def hf_tree(repo, rev, subpath=""):
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}" + (f"/{subpath}" if subpath else "")
    items = json.loads(urllib.request.urlopen(url, timeout=30).read())
    return {it["path"]: {"sha256": (it.get("lfs") or {}).get("oid"), "size": (it.get("lfs") or {}).get("size") or it.get("size")}
            for it in items if it.get("type") == "file"}


def parse_ppl(text):
    out = {}
    for k, pat in [
        ("ppl", r"(?:Final estimate:\s*PPL\s*=|Mean PPL\(Q\)\s*:)\s*([\d.]+)"),
        ("ppl_err", r"(?:Final estimate:\s*PPL\s*=\s*[\d.]+\s*\+/-\s*|Mean PPL\(Q\)\s*:\s*[\d.]+\s*[±+-]+\s*)([\d.]+)"),
        ("ppl_base", r"Mean PPL\(base\)\s*:\s*([\d.]+)"),
        ("ppl_ratio", r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([\d.]+)"),
        ("ppl_ratio_err", r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*[\d.]+\s*[±+-]+\s*([\d.]+)"),
        ("mean_kld", r"Mean\s+KLD\s*:\s*([0-9.eE+-]+)"),
        ("mean_kld_err", r"Mean\s+KLD\s*:\s*[0-9.eE+-]+\s*[±+-]+\s*([0-9.eE+-]+)"),
        ("kld_p99", r"99\.0%\s+KLD\s*:\s*([0-9.eE+-]+)"),
        ("max_kld", r"Maximum\s+KLD\s*:\s*([0-9.eE+-]+)"),
        ("same_top1_pct", r"Same\s+top\s+p\s*:\s*([\d.]+)"),
        ("same_top1_err", r"Same\s+top\s+p\s*:\s*[\d.]+\s*[±+-]+\s*([\d.]+)"),
    ]:
        m = re.search(pat, text)
        if m:
            out[k] = float(m.group(1))
    return out


def run_suite(vm_tag, model_name, repo, rev, base_spec, quant_files, extra_flags, threads, chunks, wt2_path, all_res, out_path):
    """base_spec: (base_label, list_of_hf_paths_in_order)"""
    base_label, base_hf_paths = base_spec
    print(f"\n========== WT2-40x512 SUITE: {model_name} (base={base_label}, flags={extra_flags}) ==========", flush=True)
    root_map = hf_tree(repo, rev)
    # Also fetch subdir tree if base is split inside a subdir
    sub_maps = {}
    for p in base_hf_paths:
        if "/" in p:
            sub = p.split("/")[0]
            if sub not in sub_maps:
                sub_maps[sub] = hf_tree(repo, rev, sub)
    full_map = dict(root_map)
    for sm in sub_maps.values():
        full_map.update(sm)

    # Download base model (single or split)
    local_base_files = []
    tot_base_sz = 0
    for hf_p in base_hf_paths:
        dst = f"/data/models/{os.path.basename(hf_p)}"
        ensure_hf_file(repo, rev, hf_p, dst, expected_sha=full_map[hf_p]["sha256"])
        local_base_files.append(dst)
        tot_base_sz += os.path.getsize(dst)

    kld_base = f"{KLD_DIR}/{model_name}_{base_label}_wt2_c512x{chunks}.kld"
    t0 = time.time()
    cmd = [PERP, "-m", local_base_files[0], "-f", wt2_path, "-c", "512"] + extra_flags + [
        "--chunks", str(chunks), "-t", str(threads), "--kl-divergence-base", kld_base
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    raw = r.stdout + "\n" + r.stderr
    open(f"{RES_DIR}/wt2_{model_name}_{base_label}.log", "w").write(raw)
    parsed = parse_ppl(raw)
    parsed.update({"files": base_hf_paths, "size_bytes": tot_base_sz, "elapsed_s": round(time.time() - t0, 1)})
    suite_res = {"model": model_name, "repo": repo, "rev": rev, "base_label": base_label,
                 "dataset": "wikitext-2-raw/wiki.test.raw", "chunks": chunks, "ctx": 512,
                 "extra_flags": extra_flags, "variants": {base_label: parsed}}
    all_res["suites"][model_name] = suite_res
    json.dump(all_res, open(out_path, "w"), indent=2)
    print(f"[WT2] {model_name} {base_label} BASE: {parsed}", flush=True)
    gcs_sync(vm_tag)

    # Free base model files immediately (keep only kld_base logits!)
    for f in local_base_files:
        if os.path.exists(f):
            os.remove(f)

    # Evaluate every quant against base logits
    for qlabel, q_hfp in quant_files:
        if q_hfp not in full_map:
            print(f"[WT2] SKIP {model_name} {qlabel}: {q_hfp} not in repo", flush=True)
            continue
        dst = f"/data/models/wt2_{model_name}_{qlabel}.gguf"
        _, qsha = ensure_hf_file(repo, rev, q_hfp, dst, expected_sha=full_map[q_hfp]["sha256"])
        t0 = time.time()
        cmd = [PERP, "-m", dst, "-f", wt2_path, "-c", "512"] + extra_flags + [
            "--chunks", str(chunks), "-t", str(threads), "--kl-divergence-base", kld_base, "--kl-divergence"
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        raw = r.stdout + "\n" + r.stderr
        open(f"{RES_DIR}/wt2_{model_name}_{qlabel}.log", "w").write(raw)
        parsed = parse_ppl(raw)
        parsed.update({"file": q_hfp, "size_bytes": os.path.getsize(dst), "sha256": qsha, "elapsed_s": round(time.time() - t0, 1)})
        suite_res["variants"][qlabel] = parsed
        json.dump(all_res, open(out_path, "w"), indent=2)
        print(f"[WT2] {model_name} {qlabel}: ppl={parsed.get('ppl')} ratio={parsed.get('ppl_ratio')} kld={parsed.get('mean_kld')} top1={parsed.get('same_top1_pct')}% ({parsed['elapsed_s']}s)", flush=True)
        gcs_sync(vm_tag)
        if os.path.exists(dst):
            os.remove(dst)

    if os.path.exists(kld_base):
        os.remove(kld_base)


def main():
    group = sys.argv[1]  # A or B
    threads = int(sys.argv[2])
    vm_tag = f"hs-bf16-wt2-{group.lower()}"
    wt2 = ensure_wikitext2()
    out_path = f"{RES_DIR}/exp_g_wt2_bf16_{group}.json"
    all_res = {"group": group, "threads": threads, "dataset": "wikitext-2-raw-v1 test", "chunks": 40, "ctx": 512, "suites": {}}

    if group == "A":
        suites = [
            ("qwen35_9b", "bartowski/Qwen_Qwen3.5-9B-GGUF", "182be2fd6c7bc44887d88a91cb03ff009cc9f549",
             ("BF16", ["Qwen_Qwen3.5-9B-bf16.gguf"]),
             [("Q8_0", "Qwen_Qwen3.5-9B-Q8_0.gguf"), ("Q6_K", "Qwen_Qwen3.5-9B-Q6_K.gguf"),
              ("Q5_K_M", "Qwen_Qwen3.5-9B-Q5_K_M.gguf"), ("Q4_K_M", "Qwen_Qwen3.5-9B-Q4_K_M.gguf"),
              ("IQ4_XS", "Qwen_Qwen3.5-9B-IQ4_XS.gguf"), ("Q3_K_M", "Qwen_Qwen3.5-9B-Q3_K_M.gguf")],
             ["-b", "512", "-ub", "512"]),
            ("qwen3_30b", "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF", "eea7b2be5805a5f151f8847ede8e5f9a9284bf77",
             ("BF16", ["BF16/Qwen3-30B-A3B-Instruct-2507-BF16-00001-of-00002.gguf",
                       "BF16/Qwen3-30B-A3B-Instruct-2507-BF16-00002-of-00002.gguf"]),
             [("Q8_0", "Qwen3-30B-A3B-Instruct-2507-Q8_0.gguf"), ("Q6_K", "Qwen3-30B-A3B-Instruct-2507-Q6_K.gguf"),
              ("Q5_K_M", "Qwen3-30B-A3B-Instruct-2507-Q5_K_M.gguf"), ("Q4_K_M", "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"),
              ("IQ4_XS", "Qwen3-30B-A3B-Instruct-2507-IQ4_XS.gguf"), ("Q3_K_M", "Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf")],
             []),
        ]
    else:
        suites = [
            ("qwen36_35b", "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", "5c2410d71524f4f72b023ce8daf7a80528226d5f",
             ("BF16", ["Qwen_Qwen3.6-35B-A3B-bf16/Qwen_Qwen3.6-35B-A3B-bf16-00001-of-00002.gguf",
                       "Qwen_Qwen3.6-35B-A3B-bf16/Qwen_Qwen3.6-35B-A3B-bf16-00002-of-00002.gguf"]),
             [("Q8_0", "Qwen_Qwen3.6-35B-A3B-Q8_0.gguf"), ("Q6_K", "Qwen_Qwen3.6-35B-A3B-Q6_K.gguf"),
              ("Q5_K_M", "Qwen_Qwen3.6-35B-A3B-Q5_K_M.gguf"), ("Q4_K_M", "Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf"),
              ("IQ4_XS", "Qwen_Qwen3.6-35B-A3B-IQ4_XS.gguf"), ("Q3_K_M", "Qwen_Qwen3.6-35B-A3B-Q3_K_M.gguf")],
             ["-b", "512", "-ub", "512"]),
            ("qwen3_14b", "Qwen/Qwen3-14B-GGUF", "530227a7d994db8eca5ab5ced2fb692b614357fd",
             ("Q8_0", ["Qwen3-14B-Q8_0.gguf"]),
             [("Q6_K", "Qwen3-14B-Q6_K.gguf"), ("Q5_K_M", "Qwen3-14B-Q5_K_M.gguf"), ("Q4_K_M", "Qwen3-14B-Q4_K_M.gguf")],
             []),
            ("qwen3_32b", "Qwen/Qwen3-32B-GGUF", "938a7432affaec9157f883a87164e2646ae17555",
             ("Q8_0", ["Qwen3-32B-Q8_0.gguf"]),
             [("Q6_K", "Qwen3-32B-Q6_K.gguf"), ("Q5_K_M", "Qwen3-32B-Q5_K_M.gguf"), ("Q4_K_M", "Qwen3-32B-Q4_K_M.gguf")],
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

    print(f"=== WT2 BF16 GROUP {group} DONE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
