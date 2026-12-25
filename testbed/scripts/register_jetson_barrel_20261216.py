#!/usr/bin/env python3
"""Register, before any row is taken, what the Jetson Nano must show on its 5 V / 4 A barrel supply (J25 + J48) for the
micro-USB-era results to stand for it (2026-12-16 Jetson barrel-PSU validation study).

    python3 testbed/scripts/register_jetson_barrel_20261216.py --psu "MAKER MODEL, 5 V 4 A, 5.5x2.1 mm" --j48-fitted
    python3 testbed/scripts/register_jetson_barrel_20261216.py --psu "..." --j48-fitted --out-dir /tmp/x   # dry run

Writes, read-only (chmod 444), and refuses to overwrite:
  testbed/dataset/jetson_barrel_predictions_20261216.json                 the comparison (JB-*) and the merge rule
  testbed/dataset/energy_predictions_20261216_jetson_barrel_<case>.json   one per energy run, score_energy_phase_run.py format
Baselines are read, never edited: the Jetson rows of testbed/dataset/characterisation.csv (pp512 / tg128, the
jetson_bench_tinyllama.sh protocol, -r 5) and testbed/dataset/energy_results_20261005_jetson_*.json (micro-USB, outlet 2,
the power guard, clocks locked). The PSU description is the user's fact: it is required, never defaulted.
"""
import argparse, csv, datetime, hashlib, json, os, stat, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_up = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.environ.get("HETEROSERVE_ROOT") or (_up if os.path.isdir(os.path.join(_up, "testbed", "dataset"))
                                              else "/mnt/data/KMITL/Final/HeteroServe")
DS = os.path.join(ROOT, "testbed", "dataset")
PIN = "b23701f77d47dad9de834d59ebfcbe25c9e8b46f"
# testbed/models.md: TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF @ 52e7645b (Q4_K_M: revision not recorded, bytes pinned)
SHA = {"q4km": ("tinyllama-1.1b-q4km.gguf", "Q4_K_M", "9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0"),
       "q4_0": ("tinyllama-1.1b-q4_0.gguf", "Q4_0", "da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556"),
       "q8_0": ("tinyllama-1.1b-q8_0.gguf", "Q8_0", "a4c9bb1dbaa372f6381a035fa5c02ef087aaa1ff1f843a56a22328114f03fc59"),
       "q3km": ("tinyllama-1.1b-q3km.gguf", "Q3_K_M", "ec461c4d2b60896152bca3978aa49cd70edad7298715e4222e12af1eefea2125"),
       "q6k": ("tinyllama-1.1b-q6_k.gguf", "Q6_K", "9fb2be7c8bbc0ca358ae88cef6d9e6844b81929eaffa5016a543e6f56b22cb6d")}
# Timing steps (jetson_bench_tinyllama.sh, -r 5, pp512/tg128). case -> (quant, MODE, CASES)
TIMING = [("q4km", "vulkan", "vulkan cpu"), ("q4km", "cuda", "cuda"), ("q4_0", "vulkan", "vulkan"),
          ("q8_0", "vulkan", "vulkan"), ("q3km", "vulkan", "vulkan"), ("q6k", "vulkan", "vulkan")]
# Energy runs: name -> (quant, bench-args, reps_pp, reps_tg, priority, 10-05 baseline results file or None).
# Reps = the 10-05 run's own (protocol identity); Q6_K has no 10-05 run: sized to ~120 s per invocation from its
# characterisation row (pp512 68.80 t/s -> 16 x 512 = 119 s; tg128 9.62 t/s -> 9 x 128 = 120 s).
ENERGY = {"vk_q4km": ("q4km", "-ngl 99", 18, 11, 1, "energy_results_20261005_jetson_vk_q4km.json"),
          "vk_q4_0": ("q4_0", "-ngl 99", 19, 8, 2, "energy_results_20261005_jetson_vk_q4_0.json"),
          "vk_q8_0": ("q8_0", "-ngl 99", 19, 7, 2, "energy_results_20261005_jetson_vk_q8_0.json"),
          "vk_q3km": ("q3km", "-ngl 99", 17, 8, 2, "energy_results_20261005_jetson_vk_q3km.json"),
          "vk_q6k": ("q6k", "-ngl 99", 16, 9, 2, None),
          # the CPU baseline is the redo: '-ngl 0' alone still registered Vulkan (10-05 21:04); the redo adds '-dev none'
          "cpu_q4km": ("q4km", "-ngl 0 -dev none", 3, 6, 2, "energy_results_20261005_jetson_cpu_q4km_redo.json")}
COMMON = "--cycles 3 --threads 4 --idle-before 300 --idle-after 120 --settle 30 --gap 10 --require-guard --jetson-clocks"
CODE = ["testbed/scripts/jetson_bench_tinyllama.sh", "testbed/scripts/summarise_jetson_bench.py",
        "testbed/scripts/energy_phase_run.py", "testbed/scripts/score_energy_phase_run.py", "testbed/scripts/shelly_strip.py",
        "testbed/scripts/jetson_power_guard.sh", "testbed/energy/strip.json", "testbed/models.md",
        "testbed/dataset/characterisation.csv", "ThinkPad/config/cluster.json"]
SIBLINGS = ["register_jetson_barrel_20261216.py", "jetson_barrel_20261216.sh", "score_jetson_barrel_20261216.py"]
IDLE_LOCKED_W = None   # filled from the 10-05 vk_q4km idle-before window (clocks locked), not assumed


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def band(x, pct):
    return [round(x * (1 - pct / 100), 4), round(x * (1 + pct / 100), 4)]


def write_ro(path, obj, dry):
    if os.path.exists(path):
        sys.exit("refusing to overwrite %s" % path)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False); f.write("\n")
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print("wrote%s %s %s" % (" (dry run)" if dry else "", path, sha256(path)))


def char_baseline():
    """Jetson pp512/tg128 rows by (device, file, test). Warm-start rows are listed but kept out of the mean."""
    rows = {}
    for r in csv.DictReader(open(os.path.join(DS, "characterisation.csv"))):
        if r["node_id"] != "jetson" or r["test"] not in ("pp512", "tg128"):
            continue
        rows.setdefault("%s|%s|%s" % (r["device"], r["model"], r["test"]), []).append(
            {"mean_ts": float(r["mean_ts"]), "reps": int(r["reps"]), "rep_range_pct": float(r["rep_range_pct"]),
             "start_temp_c": r["start_temp_c"], "flags": r["flags"], "date": r["date"], "source": r["source"]})
    out = {}
    for k, v in sorted(rows.items()):
        use = [x["mean_ts"] for x in v if "warm-start" not in x["flags"]] or [x["mean_ts"] for x in v]
        m = sum(use) / len(use)
        out[k] = {"baseline_ts": round(m, 4), "n_rows_used": len(use),
                  "across_run_spread_pct": round(100 * (max(use) - min(use)) / m, 3) if len(use) > 1 else None, "rows": v}
    return out


def energy_baseline(fname):
    es = json.load(open(os.path.join(DS, fname)))
    ph = {p: {f: es["phases"][p][f]["mean"] for f in ("tps", "mean_w", "j_per_token_net_trap", "j_per_token_net_counter",
                                                       "j_per_token_gross_trap", "j_per_token_gross_counter")}
          for p in ("pp", "tg")}
    return {"file": "testbed/dataset/" + fname, "sha256": sha256(os.path.join(DS, fname)), "run": es["run"],
            "outlet": es["outlet"], "idle_before_w": (es.get("idle_before") or {}).get("mean_w"),
            "idle_after_w": (es.get("idle_after") or {}).get("mean_w"), "phases": ph,
            "guard": es.get("guard"), "checks_failed_at_baseline": [c["check"] for c in es["checks"] if c["pass"] is False]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--psu", required=True, help="the barrel supply as the user states it (maker, model, rating, plug)")
    ap.add_argument("--j48-fitted", action="store_true", required=True, help="the user confirms the J48 jumper is fitted")
    ap.add_argument("--out-dir", help="write here instead of testbed/dataset (a dry run; never used for the real study)")
    a = ap.parse_args()
    dry = bool(a.out_dir)
    out_dir = os.path.abspath(a.out_dir) if dry else DS
    os.makedirs(out_dir, exist_ok=True)
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    chars = char_baseline()
    vk = energy_baseline(ENERGY["vk_q4km"][5])
    idle_locked = vk["idle_before_w"]

    timing = []
    for q, mode, cases in TIMING:
        f = SHA[q][0]
        for c in cases.split():
            for t in ("pp512", "tg128"):
                k = "%s|%s|%s" % (c, f, t)
                timing.append({"key": k, "quant": q, "mode": mode, "case": c, "test": t,
                               "baseline": chars.get(k, {}).get("baseline_ts"),
                               "baseline_rows": chars.get(k, {}).get("n_rows_used", 0)})

    energy_runs = {}
    for name, (q, bargs, rp, rt, prio, base) in ENERGY.items():
        f, _, h = SHA[q]
        b = energy_baseline(base) if base else None
        if b:
            P = b["phases"]
            pred = {p: {"tps": band(P[p]["tps"], 5), "mean_w": band(P[p]["mean_w"], 10),
                        "j_per_token_net": {"trap": band(P[p]["j_per_token_net_trap"], 10),
                                            "counter": band(P[p]["j_per_token_net_counter"], 10)}} for p in ("pp", "tg")}
            basis = ("the 10-05 micro-USB run %s, same command but --outlet 1: tokens/s +/- 5 %%, wall power and net "
                     "J/token +/- 10 %% (JB-E in jetson_barrel_predictions_20261216.json is the comparison)" % b["run"])
        else:
            pred = {}
            for p, t, wb in (("pp", "pp512", [6.0, 13.0]), ("tg", "tg128", [5.0, 13.0])):
                tp = chars["vulkan|%s|%s" % (f, t)]["baseline_ts"]
                trap = [round((wb[0] - idle_locked) / tp, 4), round((wb[1] - idle_locked) / tp, 4)]
                pred[p] = {"tps": band(tp, 5), "mean_w": wb,
                           "j_per_token_net": {"trap": trap, "counter": [round(trap[0] * 1.03, 4), round(trap[1] * 1.08, 4)]}}
            basis = ("no 10-05 energy run at Q6_K: tokens/s = its vulkan characterisation row +/- 5 %%; power a wide guess "
                     "around the 10-05 Vulkan runs (8.9 / 11.2 W at Q4_K_M); net J/token trap = (power band - the 10-05 "
                     "locked idle %.3f W) / the t/s point, counter = trap x [1.03, 1.08]. Sanity bands, not a test" % idle_locked)
        pred.update({"spread_pct_max": 5.0, "gap_pct": [-7.0, -2.0], "guard": "no trip during the run"})
        cmd = ("python3 testbed/scripts/energy_phase_run.py --node jetson --outlet 1 --outlet-name jetson --model '~/models/%s' "
               "--sha256 %s --pp 512:%d --tg 128:%d %s --bench-args '%s'" % (f, h, rp, rt, COMMON, bargs))
        ereg = {"registered": now,
                "campaign": "2026-12-16: Jetson Nano on the 5 V / 4 A barrel supply (J25 + J48), energy per token, TinyLlama "
                            "%s %s, prefill-only and decode-only at the wall (priority %d of the barrel study)" % (q, name, prio),
                "model": {"file_on_board": "~/models/" + f, "sha256": h,
                          "pin": "testbed/models.md (TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF @ 52e7645b)",
                          "verified": "re-hashed on the Jetson by the runner's preflight and by energy_phase_run.py's"},
                "build": "llama.cpp %s (clean tree, the Vulkan build) on the Jetson, ~/llama.cpp/build/bin/llama-bench %s"
                         % (PIN[:8], bargs),
                "command": cmd,
                "conditions": "MAXN on the barrel supply (%s), J48 fitted (user), the power guard running and required; "
                              "clocks locked for the whole session (--jetson-clocks), as on 10-05" % a.psu,
                "plan": "settle 30 s; idle 300 s; pp1, tg1, pp2, tg2, pp3, tg3 (10 s gaps); idle 120 s",
                "definitions": "as in energy_predictions_20261005b.json",
                "predictions": pred, "basis": basis, "baseline": b,
                "scoring": "testbed/scripts/score_energy_phase_run.py (with the guard-trip check); PASS / FAIL / N/A, as found",
                "inputs_sha256": {p: sha256(os.path.join(ROOT, p)) for p in
                                  ("testbed/scripts/energy_phase_run.py", "testbed/scripts/score_energy_phase_run.py",
                                   "testbed/scripts/shelly_strip.py", "testbed/energy/strip.json",
                                   "testbed/scripts/jetson_power_guard.sh")}}
        rpath = os.path.join(out_dir, "energy_predictions_20261216_jetson_barrel_%s.json" % name)
        write_ro(rpath, ereg, dry)
        energy_runs[name] = {"quant": q, "file": f, "sha256": h, "bench_args": bargs, "reps_pp": rp, "reps_tg": rt,
                             "priority": prio, "command": cmd, "baseline": b and b["file"],
                             "registration": os.path.relpath(rpath, ROOT) if not dry else rpath,
                             "registration_sha256": sha256(rpath)}

    reg = {
        "registered_at": now, "script": "testbed/scripts/register_jetson_barrel_20261216.py", "dry_run": dry,
        "question": "every Jetson figure so far was taken on micro-USB under the power guard. On the 5 V / 4 A barrel supply "
                    "(J25 + J48): do the throughput rows and the 10-05 wall energy still describe the board, and what does "
                    "the supply change at the wall?",
        "supply": {"psu": a.psu, "j48_fitted": "user-confirmed at registration", "outlet": 1, "outlet_name": "jetson",
                   "before": "micro-USB, outlet 2 (2026-09-25 .. the swap); guard minimum 4,750 mV, worst seen ~4.84 V"},
        "pin": {"llama_cpp": PIN, "vulkan_tree": "~/llama.cpp, clean; ~/heteroserve/build_info.json backend vulkan",
                "cuda_tree": "~/llama.cpp-cuda + testbed/patches/jetpack46-cuda102-b23701f.patch; "
                             "~/heteroserve/build_info_cuda.json backend cuda. Missing -> the CUDA case is SKIPPED and "
                             "JB-TPUT is INCOMPLETE for its rows (never run from the Vulkan BIN)"},
        "models": {q: {"file": v[0], "quant": v[1], "sha256": v[2]} for q, v in SHA.items()},
        "timing": {"script": "testbed/scripts/jetson_bench_tinyllama.sh", "reps": 5, "pp": 512, "tg": 128, "threads": 4,
                   "steps": [{"quant": q, "MODE": m, "CASES": c} for q, m, c in TIMING], "rows": timing},
        "characterisation_baseline": chars,
        "energy": {"outlet": 1, "outlet_name": "jetson", "common_args": COMMON, "runs": energy_runs,
                   "order": ["vk_q4km (P1)", "vk_q4_0", "vk_q8_0", "vk_q3km", "vk_q6k", "cpu_q4km (P2)"],
                   "locked_idle_w_10_05": idle_locked},
        "hypotheses": {
            "JB-TPUT": {"tol_pct": 3.0, "claim": "every timing row (pp512 / tg128, each case) is within 3 % of the "
                        "characterisation baseline: clocks are locked, so a supply that holds the rail changes nothing"},
            "JB-ETPS": {"tol_pct": 3.0, "claim": "each energy run's per-phase tokens/s is within 3 % of its 10-05 run"},
            "JB-IDLE": {"tol_pct": 15.0, "claim": "the locked idle floor at the wall (idle-before, apower) is within 15 % of "
                        "its 10-05 run's: the adapters' no-load losses differ, so this is the widest band"},
            "JB-E": {"tol_pct": 10.0, "claim": "per phase, wall mean power and net J/token (trapezoid) within 10 % of the "
                     "10-05 run; the direction is reported (a lower figure = the barrel adapter converts better)"},
            "JB-RAIL": {"min_mv": 4900, "claim": "POM_5V_IN never below 4,900 mV during any run (guard log), and no TRIP"},
            "JB-DCAC": {"band": [0.60, 0.95], "claim": "reported, not tested against a baseline (10-05 kept no guard log in "
                        "its run dirs): DC/AC = mean POM_5V_IN / mean wall apower per invocation; the band is a sanity band"},
            "verdicts": "HOLDS / FAILS / INCOMPLETE: FAILS if any valid compared figure is outside its tolerance; else "
                        "INCOMPLETE if a registered figure is missing, skipped, exit-N or n<5 (timing) / n<3 (energy); else "
                        "HOLDS. A warm start (cold gate NOT REACHED) is reported, not voiding"},
        "wall_efficiency_definitions": {
            "tokens_per_j_gross": "1 / j_per_token_gross_trap (wall, idle included)",
            "tokens_per_j_net": "1 / j_per_token_net_trap (wall, idle-before subtracted)",
            "dc_ac": "mean P(POM_5V_IN, guard log, mW) / mean apower (strip), same window, clock offset corrected"},
        "merge_rule": {
            "always": "the session's timing dirs are appended to the dataset's Rebuild line after scoring; rows before the "
                      "swap are micro-USB, from 2026-12-16 barrel",
            "if_JB-TPUT_and_JB-ETPS_hold": "the micro-USB throughput rows stand for the Jetson as powered either way",
            "if_JB-E_fails": "Jetson energy figures name the supply; the 10-05 J/token is reported as micro-USB's and the "
                             "barrel's beside it, the difference as the adapter's, not the board's",
            "never": "cloud figures and these wall-metered figures never mix (CLAUDE.md)"},
        "inputs_sha256": dict({p: sha256(os.path.join(ROOT, p)) for p in CODE if os.path.exists(os.path.join(ROOT, p))},
                              **{"testbed/scripts/" + s: sha256(os.path.join(HERE, s)) for s in SIBLINGS
                                 if os.path.exists(os.path.join(HERE, s))}),
    }
    missing = [t["key"] for t in timing if t["baseline"] is None]
    if missing:
        reg["timing"]["rows_without_baseline"] = missing
    write_ro(os.path.join(out_dir, "jetson_barrel_predictions_20261216.json"), reg, dry)


if __name__ == "__main__":
    main()
