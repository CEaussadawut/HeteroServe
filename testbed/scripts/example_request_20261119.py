#!/usr/bin/env python3
"""One whole test request, for the book's appendix ค (the advisor's feedback of 2026-11-19: the book showed no example
of the test data).  Read-only: it reads one run's log and writes JSON to stdout or --out.

The request is request 1 of round 1 of the four-node full evaluation of TinyLlama Q4_K_M (20 Oct 2026), on the
planner's placement (the laptop, 22 layers).  full_eval.py built it from token ids: [BOS] + GPL-3 tokens
[i*500, i*500 + body) + the question's tokens, n = 128 (qr3_tpot.py's GPL3, OFFSET and QUESTION).  This script
tokenises the same text with the pinned llama.cpp (b23701f7) and the same model file (both SHA-256 checked against
the run and the qr3 logs), decodes the reply's token ids that the run recorded with the model's own vocabulary, and
re-derives the placement's P50 (summary.json) from every request's server-side gaps (qr3_tpot.samples).

    python3 testbed/scripts/example_request_20261119.py [--out FILE] [--rerun]

--rerun also starts llama-server on 127.0.0.1:18091 with the same model, sends the rebuilt prompt with the run's
sampling settings, and compares the reply token by token (2026-11-19: 96 of 96 identical).  It refuses to start while
any llama.cpp program runs on this machine.
"""
import argparse, hashlib, json, os, subprocess, sys, time, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "testbed", "scripts"))
import qr3_tpot as Q                                                          # noqa: E402

LLAMA = "/opt/heteroserve/llama.cpp"
sys.path.insert(0, os.path.join(LLAMA, "gguf-py"))
import gguf                                                                   # noqa: E402

RUN = os.path.join(ROOT, "testbed/results/full_eval_tinyq4km_fe4_20261020_20261021_082119")
MODEL = os.path.expanduser("~/models/tinyllama-1.1b-q4km.gguf")
TOK = os.path.join(LLAMA, "build/bin/llama-tokenize")
SERVER = os.path.join(LLAMA, "build/bin/llama-server")
GPL3_SHA256 = "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"   # as the qr3 logs record it


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tokenize(text):
    path = "/tmp/example_request_%d.txt" % os.getpid()
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    try:
        out = subprocess.run([TOK, "-m", MODEL, "-f", path, "--ids", "--no-bos", "--no-escape", "--log-disable"],
                             capture_output=True, text=True, check=True).stdout
    finally:
        os.remove(path)
    return json.loads(out.strip())


def rerun(prompt, n_predict):
    busy = subprocess.run("pgrep -x llama-server; pgrep -x llama-cli; pgrep -x llama-bench; pgrep -x ggml-rpc-server",
                          shell=True, capture_output=True, text=True).stdout.split()
    if busy:
        raise SystemExit("a llama.cpp program is running here (pids %s): not starting another" % busy)
    proc = subprocess.Popen([SERVER, "-m", MODEL, "-ngl", "0", "-c", "2048", "--host", "127.0.0.1", "--port", "18091",
                             "--log-disable"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                if b"ok" in urllib.request.urlopen("http://127.0.0.1:18091/health", timeout=2).read():
                    break
            except Exception:
                time.sleep(0.5)
        payload = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 1,
                   "cache_prompt": False, "stream": False, "return_tokens": True, "ignore_eos": True}
        req = urllib.request.Request("http://127.0.0.1:18091/completion", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        r = json.loads(urllib.request.urlopen(req, timeout=300).read())
        return r.get("tokens") or [], r.get("tokens_evaluated")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--rerun", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(RUN, "run.jsonl"))]
    want = [r["data"]["sha256"] for r in rows if r["kind"] == "model_sha256" and r["data"]["host"] == "laptop"][0]
    if sha(MODEL) != want:
        raise SystemExit("the model file is not the run's")
    if sha(Q.GPL3) != GPL3_SHA256:
        raise SystemExit("GPL-3 is not the text the runs used")
    doc = tokenize(open(Q.GPL3, "rb").read().decode("utf-8"))
    qn = tokenize(Q.QUESTION)
    rd = gguf.GGUFReader(MODEL)
    toks = rd.fields["tokenizer.ggml.tokens"]
    pieces = [bytes(toks.parts[i]).decode("utf-8") for i in toks.data]
    bos = int(rd.fields["tokenizer.ggml.bos_token_id"].parts[-1][0])

    def detok(ids):
        out = b""
        for t in ids:
            p = pieces[t]
            if p.startswith("<0x") and p.endswith(">") and len(p) == 6:
                out += bytes([int(p[3:5], 16)])
            elif p not in ("<s>", "</s>", "<unk>"):
                out += p.replace("▁", " ").encode("utf-8")
        return out.decode("utf-8", errors="replace")

    req = [x["data"] for x in rows if x["kind"] == "req" and x["data"]["placement"] == "engine"
           and x["data"]["round"] == 1 and x["data"]["i"] == 0][0]
    head = [bos]
    body = req["prompt_n"] - len(head) - len(qn)
    prompt = head + doc[0:body] + qn                                    # request i = 0: doc[i*OFFSET : i*OFFSET + body]
    assert len(prompt) == req["prompt_n"]
    reply = [t for e in req["events"] for t in e[1]]
    _, sg, _, _, ttft_s, _ = Q.samples(req)
    allg = [g for x in rows if x["kind"] == "req" and x["data"]["placement"] == "engine" for g in Q.samples(x["data"])[1]]
    summ = json.load(open(os.path.join(RUN, "summary.json")))["engine"]["server_tpot"]
    if not (len(allg) == summ["n"] and round(Q.pct(allg, 50), 2) == summ["p50"]):
        raise SystemExit("the placement's P50 does not re-derive from the log")
    res = {"run": os.path.relpath(RUN, ROOT), "placement": "engine (laptop 22)", "round": 1, "request": 1,
           "model_sha256": want, "gpl3_sha256": GPL3_SHA256, "prompt_n": req["prompt_n"], "n_predict": req["n_predict"],
           "body_tokens": body, "question_tokens": len(qn), "prompt_ids": prompt, "prompt_text": detok(prompt),
           "doc_text": detok(doc[:body]), "question_text": detok(qn), "reply_ids": reply, "reply_text": detok(reply),
           "event_example": [e[:5] for e in req["events"][:3]],
           "event_fields": "[client seconds since the request was sent, [token ids], server predicted_n, server "
                           "predicted_ms (cumulative), server prompt_ms]",
           "server_gaps_ms_first": [round(g, 3) for g in sg[:8]], "server_gaps_n": len(sg), "server_ttft_ms": ttft_s,
           "placement_gaps_n": len(allg), "placement_p50_ms": round(Q.pct(allg, 50), 2), "n_reply_tokens": len(reply),
           "done_s": req.get("done_s"), "reproduced": None}
    if a.rerun:
        got, evaluated = rerun(prompt, req["n_predict"])
        same = sum(1 for x, y in zip(got, reply) if x == y)
        first = next((i for i, (x, y) in enumerate(zip(got, reply)) if x != y), None)
        res["reproduced"] = {"tokens_evaluated": evaluated, "identical": same, "of": len(reply), "first_diff": first,
                             "date": time.strftime("%Y-%m-%d")}
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
