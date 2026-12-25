#!/usr/bin/env python3
"""`reproduce.py verify` with its families split into jobs that run side by side (26 Dec 2026): the same functions and the same
comparison, one process and one scratch folder per family, and per run folder in rundirs and sessions.

    python3 testbed/scripts/verify_parallel.py [ROOT] [--jobs 6] [--only FAMILY,...] [--match TEXT] [--log FILE]

ROOT is the project or a clone of the release (default: the one this file is in). HOME decides which model files and laptop
logs the scorers read, as for the plain command (a release: HOME=<ROOT>/laptop_home). --match keeps the run folders whose
path holds TEXT. Prints every check that is not a MATCH, then the totals; --log appends every line to FILE (keep it outside
ROOT's record). Exit 0 only when nothing differs, nothing errs and no file of ROOT's record was touched."""
import argparse, concurrent.futures as cf, contextlib, glob, importlib.util, io, os, shutil, sys, tempfile, time
sys.dont_write_bytecode = True


def load(root):
    s = importlib.util.spec_from_file_location("reproduce", os.path.join(root, "testbed", "scripts", "reproduce.py"))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


def job(root, fam, i):
    rp, tmp, t0 = load(root), tempfile.mkdtemp(prefix="heteroserve-repro-"), time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):                        # some scorers print their tables
            r = rp.FAMILIES[fam](tmp) if i is None else rp.rescore(tmp, [(rp.scored_run_dirs() if fam == "rundirs" else rp.scored_sessions())[i]], fam)
    except Exception as e:
        r = [("%s[%s]" % (fam, i), "ERROR", "%s: %s" % (type(e).__name__, e))]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return fam, r, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only"); ap.add_argument("--match"); ap.add_argument("--log"); a = ap.parse_args()
    root = os.path.abspath(a.root); rp = load(root); fams = a.only.split(",") if a.only else list(rp.FAMILIES)
    rec = lambda: {p: os.stat(p).st_mtime_ns for p in glob.glob(os.path.join(rp.DS, "*")) + glob.glob(os.path.join(rp.RESD, "**"), recursive=True) if os.path.isfile(p)}
    todo = []
    for f in fams:
        L = rp.scored_run_dirs() if f == "rundirs" else rp.scored_sessions() if f == "sessions" else None
        if L is None: todo.append((f, None))
        else: todo += [(f, i) for i, j in enumerate(L) if not a.match or a.match in j[0]]
    slow = ("costs", "energy", "pool", "dataset", "0930")                      # the long whole families first
    todo.sort(key=lambda x: slow.index(x[0]) if x[0] in slow else 9)
    before, t0, rows, times = rec(), time.time(), [], []
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for fu in cf.as_completed([ex.submit(job, root, f, i) for f, i in todo]):
            fam, r, dt = fu.result(); rows += [(fam,) + x for x in r]; times.append((dt, fam, r[0][0] if r else ""))
    after = rec(); touched = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    order = list(rp.FAMILIES); rows.sort(key=lambda r: (order.index(r[0]), r[1])); bad = sum(r[2] in ("DIFF", "ERROR", "WRITABLE") for r in rows)
    out = ["%-8s %-9s %-62s %s" % (f, v, it, n[:220]) for f, it, v, n in rows]
    out.append("record untouched: %s" % ("yes" if not touched else "NO: %s" % [os.path.relpath(p, root) for p in touched][:10]))
    out.append("%d checks, %d failing (%d jobs, %d at a time, %.0f s)" % (len(rows), bad, len(todo), a.jobs, time.time() - t0))
    if a.log: open(a.log, "a", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join([l for l in out[:-2] if " MATCH " not in l] + out[-2:]))
    print("slowest:", "; ".join("%.0f s %s %s" % (d, f, os.path.basename(os.path.dirname(x)) or x) for d, f, x in sorted(times, reverse=True)[:6]))
    return 1 if bad or touched else 0


if __name__ == "__main__":
    sys.exit(main())
