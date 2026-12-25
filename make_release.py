#!/usr/bin/env python3
"""Build the folder of the 26 December 2026 release of code and data (v2026.12.26). Nothing here publishes anything.

    python3 .handoff/assets/release-2026-12-26/make_release.py OUT

OUT is a new folder outside the project. The release is laid out like the project, so testbed/scripts/reproduce.py runs from
it unchanged. In order:
1. copy an allowlist of the project (DIRS, FILES) without what left_out() names, and the laptop's ~/logs, which the A/B scorers
   pair with each arm-run's client log, so verify needs all of them;
2. add the static files beside this script (licences, citation, .gitignore, the list of model files), and this script;
3. run redact.py on OUT: the home Wi-Fi names, the routers' MAC addresses and the cloud project's IDs become placeholders. That
   script names the real values, so it is not part of the release;
4. regenerate testbed/dataset/MANIFEST.json, list the read-only files, and write README.md with the counts.
It prints the files that quote a SHA-256 of a file step 3 changed, for the README's "What was changed for publication"."""
import glob, hashlib, json, os, re, shutil, stat, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FILES = ["testbed/" + f for f in ("README.md", "REPRODUCE.md", "models.md", "benchmarks.md", "energy.md", "prima.md", "node-jetson.md", "node-pi4.md", "node-pi5.md")]
DIRS = ["testbed/" + d for d in ("scripts", "tests", "patches", "dataset", "results", "energy")] + ["ThinkPad", "Pi5", "Pi4", "Jetson"] + \
       [".handoff/assets/" + d for d in ("pd-2026-09-29", "placement-2026-09-30", "prima-2026-09-30", "qr3-2026-09-30")]
JUNK = ("__pycache__", ".pytest_cache", ".handoff")
VERIFY_LOG = "verify_full_20261226.log"
UNPINNED = ("hs-arch-c3d", "hs-arch-c4a", "hs-gpu-t4", "hs-gpu-v100", "hs-frontier-m3", "hs-frontier-235b", "hs-bf16-14b-32b", "hs-gpu-l4-full")
CHAINS = re.compile(r"^(chain\w*|fe4_chain|fe4_night|night_chain|prima_chain|qr3_chain|sched2_chain)_\d{8}\w*\.log$")


def left_out(rel):
    """The run chains' and earlier verification logs, and the cloud runs of an unpinned llama.cpp (VETTED.md there says which)."""
    d, f = os.path.split(rel)
    if d == "testbed/results": return bool(CHAINS.match(f)) or (f.startswith("verify_") and f.endswith(".log") and f != VERIFY_LOG)
    return rel.startswith("testbed/results/gcp_20261120_ext/") and rel.split("/")[3] in UNPINNED


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def copy(out):
    n, skipped = 0, []
    def put(src, rel):
        nonlocal n
        os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True); shutil.copy2(src, os.path.join(out, rel)); n += 1
    for f in FILES: put(os.path.join(ROOT, f), f)
    for d in DIRS:
        for dp, dns, fs in os.walk(os.path.join(ROOT, d)):
            dns[:] = sorted(x for x in dns if x not in JUNK)
            for f in sorted(fs):
                rel = os.path.relpath(os.path.join(dp, f), ROOT)
                if f.endswith((".pyc", ".swp", "~")): continue
                if left_out(rel): skipped.append(rel); continue
                put(os.path.join(dp, f), rel)
    for f in sorted(os.listdir(os.path.expanduser("~/logs"))): put(os.path.join(os.path.expanduser("~/logs"), f), "laptop_home/logs/" + f)
    S = os.path.join(HERE, "static")
    for f in ("LICENSE", "LICENSE-DATA", "CITATION.cff", ".gitignore"): put(os.path.join(S, f), f)
    put(os.path.join(S, "MODELS_README.txt"), "laptop_home/.cache/heteroserve-models/README.txt"); put(__file__, "make_release.py")
    return n, skipped


def main():
    if len(sys.argv) != 2: sys.exit(__doc__)
    out = os.path.abspath(sys.argv[1])
    if out == ROOT or out.startswith(ROOT + os.sep) or os.path.exists(out): sys.exit("refused: %s exists or is inside the project" % out)
    assert os.path.exists(os.path.join(ROOT, "testbed", "results", VERIFY_LOG)), "no " + VERIFY_LOG
    n, skipped = copy(out); print("copied %d files; left out %d: %s" % (n, len(skipped), sorted({"/".join(s.split("/")[2:4]) for s in skipped})))
    r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "redact.py"), out], capture_output=True, text=True)
    open(os.path.join(HERE, "redact.log"), "w", encoding="utf-8").write(r.stdout + r.stderr); print(r.stdout.strip().splitlines()[-2:]); assert r.returncode == 0
    changed = [l.split(None, 1)[1] for l in r.stdout.splitlines() if re.match(r"^ *\d+  \S", l)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    m = subprocess.run([sys.executable, "testbed/scripts/reproduce.py", "manifest"], cwd=out, env=env, capture_output=True, text=True); assert m.returncode == 0, m.stderr
    nm = int(re.search(r"(\d+) files", m.stdout).group(1))
    ro = sorted(os.path.relpath(os.path.join(dp, f), out) for dp, _, fs in os.walk(out) for f in fs if not os.stat(os.path.join(dp, f)).st_mode & stat.S_IWUSR)
    open(os.path.join(out, "READ_ONLY_FILES.txt"), "w", encoding="utf-8").write("\n".join(ro) + "\n")
    before = {sha(os.path.join(ROOT, f)): f for f in changed if os.path.exists(os.path.join(ROOT, f))}           # hashes the redaction broke
    quoting, rx = {}, re.compile(r"\b[0-9a-f]{64}\b")
    for p in glob.glob(os.path.join(out, "testbed", "**", "*"), recursive=True):
        if os.path.isfile(p) and p.endswith((".json", ".md", ".log", ".txt", ".jsonl", ".tsv")) and os.path.getsize(p) < 5e6:
            for h in set(rx.findall(open(p, encoding="utf-8", errors="replace").read())) & set(before): quoting.setdefault(before[h], []).append(os.path.relpath(p, out))
    strip = [q for q in quoting.get("testbed/energy/strip.json", []) if q.startswith("testbed/dataset/") and "MANIFEST" not in q]
    t = open(os.path.join(HERE, "static", "README.md"), encoding="utf-8").read()
    for k, v in (("{N_READONLY}", len(ro)), ("{N_MANIFEST}", "{:,}".format(nm)), ("{N_REDACTED}", len(changed)), ("{N_STRIP}", len(strip))):
        assert k in t, k; t = t.replace(k, str(v))
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(t)
    print("read-only %d, manifest %d, redacted files %d" % (len(ro), nm, len(changed)))
    for f, q in sorted(quoting.items()): print("quotes the original %s: %d files: %s" % (f, len(q), sorted(q)[:4]))
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs); print("release: %d files, %.0f MB" % (sum(len(fs) for _, _, fs in os.walk(out)), size / 1e6))


if __name__ == "__main__":
    main()
