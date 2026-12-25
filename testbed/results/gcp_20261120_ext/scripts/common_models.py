#!/usr/bin/env python3
"""Pinned HeteroServe model catalog (exact repos, revisions, filenames, SHA-256 from testbed/models.md).
Uses aria2c multi-connection HTTP/1.1 + VPC mirror fallback + curl --http1.1 --retry-all-errors."""
import hashlib
import os
import shutil
import subprocess

MODELS = {
    "tinyllama_q3km": {
        "repo": "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        "rev": "52e7645ba7c309695bec7ac98f4f005b139cf465",
        "file": "tinyllama-1.1b-chat-v1.0.Q3_K_M.gguf",
        "sha256": "ec461c4d2b60896152bca3978aa49cd70edad7298715e4222e12af1eefea2125",
    },
    "tinyllama_q4_0": {
        "repo": "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        "rev": "52e7645ba7c309695bec7ac98f4f005b139cf465",
        "file": "tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
        "sha256": "da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556",
    },
    "tinyllama_q4km": {
        "repo": "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        "rev": "52e7645ba7c309695bec7ac98f4f005b139cf465",
        "file": "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        "sha256": "9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0",
    },
    "tinyllama_q6k": {
        "repo": "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        "rev": "52e7645ba7c309695bec7ac98f4f005b139cf465",
        "file": "tinyllama-1.1b-chat-v1.0.Q6_K.gguf",
        "sha256": "9fb2be7c8bbc0ca358ae88cef6d9e6844b81929eaffa5016a543e6f56b22cb6d",
    },
    "tinyllama_q8_0": {
        "repo": "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        "rev": "52e7645ba7c309695bec7ac98f4f005b139cf465",
        "file": "tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
        "sha256": "a4c9bb1dbaa372f6381a035fa5c02ef087aaa1ff1f843a56a22328114f03fc59",
    },
    "qwen35_9b_q4km": {
        "repo": "bartowski/Qwen_Qwen3.5-9B-GGUF",
        "rev": "182be2fd6c7bc44887d88a91cb03ff009cc9f549",
        "file": "Qwen_Qwen3.5-9B-Q4_K_M.gguf",
        "sha256": "d784ce9eda1a5a7b51e8f705a9e6310844bf4f173654d115823c775fdea56d43",
    },
    "qwen3_14b_q4km": {
        "repo": "Qwen/Qwen3-14B-GGUF",
        "rev": "530227a7d994db8eca5ab5ced2fb692b614357fd",
        "file": "Qwen3-14B-Q4_K_M.gguf",
        "sha256": "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0",
    },
    "qwen3_30b_q6k": {
        "repo": "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
        "rev": "eea7b2be5805a5f151f8847ede8e5f9a9284bf77",
        "file": "Qwen3-30B-A3B-Instruct-2507-Q6_K.gguf",
        "sha256": "b1a3ed3bc584d58d25253c408cbbf894f974dffa2df74e016469289e686ef701",
    },
    "qwen3_30b_q3km": {
        "repo": "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
        "rev": "eea7b2be5805a5f151f8847ede8e5f9a9284bf77",
        "file": "Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf",
        "sha256": "e145c9d2f5d11c9583eb099aa75100b7ab943e77d5240c9a2cd936f81c89ef43",
    },
    "qwen36_35b_q6k": {
        "repo": "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF",
        "rev": "5c2410d71524f4f72b023ce8daf7a80528226d5f",
        "file": "Qwen_Qwen3.6-35B-A3B-Q6_K.gguf",
        "sha256": "a97ef79439194d8ec722bc0b6c316f0c41c0b477b35bbae8177c772ecbb0eb91",
    },
    "qwen3_32b_q8_0": {
        "repo": "Qwen/Qwen3-32B-GGUF",
        "rev": "938a7432affaec9157f883a87164e2646ae17555",
        "file": "Qwen3-32B-Q8_0.gguf",
        "sha256": "2c50eb8aad05047dbf24fa014eb621adf552e14176cabe0c5db4ef38c91e2169",
    },
    "qwen3_32b_q6k": {
        "repo": "Qwen/Qwen3-32B-GGUF",
        "rev": "938a7432affaec9157f883a87164e2646ae17555",
        "file": "Qwen3-32B-Q6_K.gguf",
        "sha256": "c4c7c3cb6da260df1fe1d3cfd090a32dc7cc348f1278158be18e301f390d6f6e",
    },
    "qwen3_32b_q4km": {
        "repo": "Qwen/Qwen3-32B-GGUF",
        "rev": "938a7432affaec9157f883a87164e2646ae17555",
        "file": "Qwen3-32B-Q4_K_M.gguf",
        "sha256": "efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689",
    },
}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def robust_download(url, dst_part):
    ddir = os.path.dirname(dst_part)
    fname = os.path.basename(dst_part)
    if shutil.which("aria2c"):
        for attempt in range(6):
            cmd = [
                "aria2c", "-x", "16", "-s", "16", "-k", "4M",
                "--max-tries=10", "--retry-wait=2", "--allow-overwrite=true",
                "--auto-file-renaming=false", "--continue=true",
                "--console-log-level=warn", "--summary-interval=30",
                "-d", ddir, "-o", fname, url,
            ]
            r = subprocess.run(cmd)
            if r.returncode == 0 and os.path.exists(dst_part) and not os.path.exists(dst_part + ".aria2"):
                return
            print(f"[ARIA2 RETRY {attempt+1}/6] rc={r.returncode}", flush=True)
        # Clean up pre-allocated aria2 sparse file before curl fallback!
        for p in (dst_part, dst_part + ".aria2"):
            if os.path.exists(p):
                os.remove(p)
    subprocess.run([
        "curl", "--http1.1", "-fL", "-C", "-",
        "--retry", "15", "--retry-all-errors", "--retry-delay", "2",
        "-o", dst_part, url,
    ], check=True)

def ensure_model(key, model_dir="/data/models"):
    m = MODELS[key]
    os.makedirs(model_dir, exist_ok=True)
    dst = os.path.join(model_dir, f"{key}.gguf")
    if os.path.exists(dst):
        got = sha256_file(dst)
        if m["sha256"] is None or got == m["sha256"]:
            print(f"[MODEL OK] {key} ({got[:16]})", flush=True)
            return dst, got
        print(f"[MODEL MISMATCH] {key} got {got[:16]}, re-downloading", flush=True)
        os.remove(dst)
    # Try local VPC mirror on hs-c3-22 (10.148.0.11:8888) first if we're not hs-c3-22
    tmp = dst + ".part"
    if os.uname().nodename != "hs-c3-22":
        mirror_url = f"http://10.148.0.11:8888/{key}.gguf"
        r = subprocess.run(["curl", "-sfI", "--max-time", "2", mirror_url], capture_output=True)
        if r.returncode == 0:
            print(f"[VPC MIRROR] {key} <- {mirror_url}", flush=True)
            robust_download(mirror_url, tmp)
            got = sha256_file(tmp)
            if not m["sha256"] or got == m["sha256"]:
                os.rename(tmp, dst)
                print(f"[MODEL VERIFIED VIA VPC] {key} sha256={got[:16]}", flush=True)
                return dst, got
            os.remove(tmp)
    url = f"https://huggingface.co/{m['repo']}/resolve/{m['rev']}/{m['file']}"
    print(f"[DOWNLOAD] {key} <- {url}", flush=True)
    robust_download(url, tmp)
    got = sha256_file(tmp)
    if m["sha256"] and got != m["sha256"]:
        os.remove(tmp)
        raise RuntimeError(f"SHA-256 mismatch for {key}: got {got}, expected {m['sha256']}")
    os.rename(tmp, dst)
    print(f"[MODEL VERIFIED] {key} sha256={got[:16]} size={os.path.getsize(dst)}", flush=True)
    return dst, got

def ensure_hf_file(repo, rev, filename, dst, expected_sha=None):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        got = sha256_file(dst)
        if expected_sha is None or got == expected_sha:
            print(f"[FILE OK] {os.path.basename(dst)} ({got[:16]})", flush=True)
            return dst, got
        os.remove(dst)
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{filename}"
    tmp = dst + ".part"
    print(f"[DOWNLOAD] {os.path.basename(dst)} <- {url}", flush=True)
    robust_download(url, tmp)
    got = sha256_file(tmp)
    if expected_sha and got != expected_sha:
        os.remove(tmp)
        raise RuntimeError(f"SHA mismatch for {filename}: {got} vs {expected_sha}")
    os.rename(tmp, dst)
    print(f"[FILE VERIFIED] {os.path.basename(dst)} sha256={got[:16]} size={os.path.getsize(dst)}", flush=True)
    return dst, got
