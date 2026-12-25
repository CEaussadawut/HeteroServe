#!/usr/bin/env python3
"""Score a jetson_barrel_20261216.sh session against testbed/dataset/jetson_barrel_predictions_20261216.json.

    python3 testbed/scripts/score_jetson_barrel_20261216.py testbed/results/jetson_barrel_session_<stamp> \\
        --registration testbed/dataset/jetson_barrel_predictions_20261216.json [--out JSON]

Timing (JB-TPUT): every llama-bench JSONL record in each timing dir's run.log, filed under the '##### case NAME' block it
sits in, against the registration's characterisation baseline (the mean of the non-warm-start Jetson rows at that
device|model|test). The rep range is within-run and reported as such; the across-run comparison is the baseline delta.
Energy (JB-ETPS, JB-IDLE, JB-E, JB-RAIL, JB-DCAC): each energy dir's score.json (score_energy_phase_run.py) against its
10-05 run (the registration's baseline block). DC/AC joins the guard-log slice (POM_5V_IN, 1 Hz, board clock HH:MM:SS)
to each invocation's window, corrected by the measured board-laptop clock offset.
Nothing is filled in: a value the session does not give stays None and None never passes. Verdicts HOLDS / FAILS /
INCOMPLETE as registered.
"""
import argparse, datetime, json, os, re, statistics, sys

CASE = re.compile(r"^##### case (.+?): ")
EXIT = re.compile(r"^EXIT_(.+)=(\d+)")


def pct(new, old):
    return None if new is None or not old else 100.0 * (new - old) / old


def timing_dir(d):
    """{(case, test): {...}} from a jetson_bench_tinyllama.sh run.log."""
    out, case, exits, warm = {}, None, {}, {}
    p = os.path.join(d, "run.log")
    if not os.path.exists(p):
        return out, {"missing": p}
    for ln in open(p, errors="replace"):
        ln = ln.rstrip("\n")
        m = CASE.match(ln)
        if m:
            case = m.group(1)
            continue
        if ln.startswith("cold gate:") and case and "NOT REACHED" in ln:
            warm[case] = True
        m = EXIT.match(ln)
        if m:
            exits[m.group(1)] = int(m.group(2))
            continue
        if ln.startswith("{") and case:
            try:
                j = json.loads(ln)
            except ValueError:
                continue
            test = "pp%d" % j["n_prompt"] if j.get("n_gen", 0) == 0 else "tg%d" % j["n_gen"]
            s = j.get("samples_ts") or []
            out[(case, os.path.basename(j.get("model_filename", "")), test)] = {
                "mean_ts": j.get("avg_ts"), "n": len(s), "backends": j.get("backends"), "n_gpu_layers": j.get("n_gpu_layers"),
                "build_commit": j.get("build_commit"),
                "rep_range_pct": (100.0 * (max(s) - min(s)) / statistics.fmean(s)) if s else None}
    for k, v in out.items():
        v["exit"] = exits.get(k[0])
        v["warm_start"] = bool(warm.get(k[0]))
    return out, {"exits": exits}


def guard_series(edir):
    """[(laptop_epoch, mV, mW)] from the slice, board clock corrected to the laptop's."""
    mp, sp = os.path.join(edir, "guard_meta.txt"), os.path.join(edir, "power-guard.slice.log")
    if not (os.path.exists(mp) and os.path.exists(sp)):
        return None, "no guard slice"
    meta = dict(ln.split(" ", 1) for ln in open(mp).read().split("\n") if " " in ln)
    try:
        lb, bb, la = float(meta["laptop_before"]), float(meta["board_before"]), float(meta["laptop_after_ping"])
        tz = meta["board_tz"].strip(); day = datetime.date.fromisoformat(meta["board_date"].strip())
    except (KeyError, ValueError) as e:
        return None, "guard_meta incomplete: %s" % e
    offset = bb - (lb + la) / 2.0          # board - laptop, s (ssh round trip midpoint)
    tzinfo = datetime.datetime.strptime(tz, "%z").tzinfo
    out, prev = [], None
    for ln in open(sp, errors="replace"):
        m = re.match(r"(\d\d):(\d\d):(\d\d) V=(\d+) I=(\d+) P=(\d+)", ln)
        if not m:
            continue
        hms = tuple(int(x) for x in m.group(1, 2, 3))
        if prev is not None and hms < prev:
            day += datetime.timedelta(days=1)       # midnight rollover
        prev = hms
        t = datetime.datetime(day.year, day.month, day.day, *hms, tzinfo=tzinfo).timestamp() - offset
        out.append((t, int(m.group(4)), int(m.group(6))))
    return out, "offset %.3f s" % offset


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session")
    ap.add_argument("--registration", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    reg = json.load(open(a.registration))
    H = reg["hypotheses"]
    steps = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(a.session, "steps.tsv")) if ln.strip()]
    s = {"session": a.session, "registration": a.registration, "registered_at": reg["registered_at"],
         "scored": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "steps": steps,
         "timing": [], "energy": {}, "verdicts": {}}

    # ---- timing -------------------------------------------------------------------------------------------------------
    got = {}
    for n, name, rc, d in steps:
        if name.startswith("timing_") and d and os.path.isdir(d):
            rows, info = timing_dir(d)
            for k, v in rows.items():
                got[k] = dict(v, dir=d)
    skipped = {name for n, name, rc, d in steps if rc == "SKIP"}
    for r in reg["timing"]["rows"]:
        k = (r["case"], r["key"].split("|")[1], r["test"])
        g = got.get(k)
        row = {"key": r["key"], "baseline": r["baseline"], "new": g and g["mean_ts"], "n": g and g["n"],
               "delta_pct": pct(g and g["mean_ts"], r["baseline"]), "rep_range_pct": g and g["rep_range_pct"],
               "warm_start": g and g["warm_start"], "exit": g and g["exit"],
               "skipped": ("timing_%s_%s" % (r["quant"], r["mode"])) in skipped}
        valid = g is not None and g["exit"] == 0 and (g["n"] or 0) >= 5 and r["baseline"] is not None
        row["pass"] = None if not valid else abs(row["delta_pct"]) <= H["JB-TPUT"]["tol_pct"]
        s["timing"].append(row)

    # ---- energy -------------------------------------------------------------------------------------------------------
    for name, er in reg["energy"]["runs"].items():
        d = next((dd for n, nm, rc, dd in steps if nm == "energy_" + name and dd), None)
        sc = os.path.join(d, "score.json") if d else None
        e = {"dir": d, "priority": er["priority"], "baseline": er["baseline"], "checks": []}
        if not sc or not os.path.exists(sc):
            e["status"] = "MISSING"
            s["energy"][name] = e
            continue
        S = json.load(open(sc))
        ereg = json.load(open(er["registration"])) if os.path.exists(er["registration"]) else {}
        B = (ereg.get("baseline") or {})
        e["registered_checks"] = {"pass": sum(c["pass"] is True for c in S["checks"]),
                                  "fail": [c["check"] for c in S["checks"] if c["pass"] is False],
                                  "na": [c["check"] for c in S["checks"] if c["pass"] is None]}
        idle = (S.get("idle_before") or {}).get("mean_w")
        e["idle_before_w"] = idle
        e["idle_vs_10_05_pct"] = pct(idle, B.get("idle_before_w"))
        e["guard"] = S.get("guard")
        e["phases"] = {}
        gs, gnote = guard_series(d)
        e["guard_join"] = gnote
        for ph in ("pp", "tg"):
            P = S["phases"][ph]
            m = lambda f: (P.get(f) or {}).get("mean")
            n_inv = (P.get("tps") or {}).get("n", 0)
            jg, jn = m("j_per_token_gross_trap"), m("j_per_token_net_trap")
            pe = {"n_invocations": n_inv, "tps": m("tps"), "mean_w": m("mean_w"), "j_net_trap": jn,
                  "j_net_counter": m("j_per_token_net_counter"), "j_gross_trap": jg,
                  "tokens_per_j_gross": (1.0 / jg) if jg else None, "tokens_per_j_net": (1.0 / jn) if jn else None}
            bp = (B.get("phases") or {}).get(ph)
            if bp:
                pe["vs_10_05_pct"] = {"tps": pct(pe["tps"], bp["tps"]), "mean_w": pct(pe["mean_w"], bp["mean_w"]),
                                      "j_net_trap": pct(jn, bp["j_per_token_net_trap"]),
                                      "j_gross_trap": pct(jg, bp["j_per_token_gross_trap"]),
                                      "tokens_per_j_gross": pct(pe["tokens_per_j_gross"],
                                                                1.0 / bp["j_per_token_gross_trap"])}
            # DC/AC and the rail per invocation
            dcac, vmin = [], []
            for inv in S["invocations"]:
                if inv["phase"] != ph or "start" not in inv["bench"] or "end" not in inv["bench"] or gs is None:
                    continue
                w = [x for x in gs if inv["bench"]["start"] <= x[0] <= inv["bench"]["end"]]
                ac = (inv.get("energy") or {}).get("mean_w")
                if w and ac:
                    dcac.append((statistics.fmean(x[2] for x in w) / 1000.0) / ac)
                    vmin.append(min(x[1] for x in w))
            pe["dc_ac"] = statistics.fmean(dcac) if len(dcac) == n_inv and n_inv else None
            pe["rail_min_mv"] = min(vmin) if len(vmin) == n_inv and n_inv else None
            e["phases"][ph] = pe
            ok = n_inv >= 3
            tol = H["JB-ETPS"]["tol_pct"]
            if bp:
                e["checks"] += [
                    {"h": "JB-ETPS", "check": "%s t/s within %g %% of 10-05" % (ph, tol), "value": pe["vs_10_05_pct"]["tps"],
                     "pass": None if not ok or pe["tps"] is None else abs(pe["vs_10_05_pct"]["tps"]) <= tol},
                    {"h": "JB-E", "check": "%s wall W within %g %% of 10-05" % (ph, H["JB-E"]["tol_pct"]),
                     "value": pe["vs_10_05_pct"]["mean_w"],
                     "pass": None if not ok or pe["mean_w"] is None else abs(pe["vs_10_05_pct"]["mean_w"]) <= H["JB-E"]["tol_pct"]},
                    {"h": "JB-E", "check": "%s net J/token (trap) within %g %% of 10-05" % (ph, H["JB-E"]["tol_pct"]),
                     "value": pe["vs_10_05_pct"]["j_net_trap"],
                     "pass": None if not ok or jn is None else abs(pe["vs_10_05_pct"]["j_net_trap"]) <= H["JB-E"]["tol_pct"]}]
            e["checks"] += [
                {"h": "JB-RAIL", "check": "%s POM_5V_IN min >= %d mV" % (ph, H["JB-RAIL"]["min_mv"]), "value": pe["rail_min_mv"],
                 "pass": None if pe["rail_min_mv"] is None else pe["rail_min_mv"] >= H["JB-RAIL"]["min_mv"]},
                {"h": "JB-DCAC", "check": "%s DC/AC in %s (sanity)" % (ph, H["JB-DCAC"]["band"]), "value": pe["dc_ac"],
                 "pass": None if pe["dc_ac"] is None else H["JB-DCAC"]["band"][0] <= pe["dc_ac"] <= H["JB-DCAC"]["band"][1]}]
        if B.get("idle_before_w") is not None:
            e["checks"].append({"h": "JB-IDLE", "check": "locked idle within %g %% of 10-05" % H["JB-IDLE"]["tol_pct"],
                                "value": e["idle_vs_10_05_pct"],
                                "pass": None if idle is None else abs(e["idle_vs_10_05_pct"]) <= H["JB-IDLE"]["tol_pct"]})
        g = S.get("guard") or {}
        e["checks"].append({"h": "JB-RAIL", "check": "no guard TRIP during the run", "value": [g.get("trips_before"), g.get("trips_after")],
                            "pass": None if g.get("trips_after") is None else g["trips_after"] == g["trips_before"]})
        e["status"] = "SCORED"
        s["energy"][name] = e

    # ---- verdicts -----------------------------------------------------------------------------------------------------
    def verdict(results):
        if any(r is False for r in results):
            return "FAILS"
        if not results or any(r is None for r in results):
            return "INCOMPLETE"
        return "HOLDS"
    s["verdicts"]["JB-TPUT"] = verdict([r["pass"] for r in s["timing"]])
    for h in ("JB-ETPS", "JB-IDLE", "JB-E", "JB-RAIL"):
        res = []
        for name, e in s["energy"].items():
            if e["status"] != "SCORED":
                if h != "JB-IDLE" or e.get("baseline"):
                    res.append(None)
                continue
            res += [c["pass"] for c in e["checks"] if c["h"] == h]
        s["verdicts"][h] = verdict(res)
    s["verdicts"]["JB-DCAC"] = "REPORTED (sanity: %s)" % verdict(
        [c["pass"] for e in s["energy"].values() if e["status"] == "SCORED" for c in e["checks"] if c["h"] == "JB-DCAC"])
    with open(a.out or os.path.join(a.session, "session_score.json"), "w") as f:
        json.dump(s, f, indent=1)
    report(s)


def _f(x, nd=2):
    return "?" if x is None else ("%+.*f" % (nd, x) if isinstance(x, float) and nd < 0 else "%.*f" % (abs(nd), x))


def report(s):
    P = {True: "PASS", False: "FAIL", None: "N/A"}
    print("## Timing vs characterisation.csv (JB-TPUT)\n")
    print("| row | baseline t/s | new t/s | delta % | n | within-run range % | flags | |\n|---|---|---|---|---|---|---|---|")
    for r in s["timing"]:
        fl = ",".join(x for x, on in (("SKIPPED", r["skipped"]), ("warm-start", r["warm_start"]),
                                      ("exit-%s" % r["exit"], r["exit"] not in (0, None))) if on) or "-"
        print("| %s | %s | %s | %s | %s | %s | %s | %s |" % (r["key"], _f(r["baseline"]), _f(r["new"]), _f(r["delta_pct"]),
              r["n"] if r["n"] is not None else "?", _f(r["rep_range_pct"]), fl, P[r["pass"]]))
    print("\n## Energy vs energy_results_20261005_jetson_* (AC wall)\n")
    print("| run | ph | t/s | W | J/tok net trap | tok/J gross | dt/s % | dW % | dJ net % | DC/AC | rail min mV |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for name, e in s["energy"].items():
        if e["status"] != "SCORED":
            print("| %s | - | %s |  |  |  |  |  |  |  |  |" % (name, e["status"])); continue
        for ph, p in e["phases"].items():
            v = p.get("vs_10_05_pct") or {}
            print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (name, ph, _f(p["tps"]), _f(p["mean_w"]),
                  _f(p["j_net_trap"], 4), _f(p["tokens_per_j_gross"]), _f(v.get("tps")), _f(v.get("mean_w")),
                  _f(v.get("j_net_trap")), _f(p["dc_ac"], 3), p["rail_min_mv"] if p["rail_min_mv"] is not None else "?"))
        print("|  | idle | | %s (%s %% vs 10-05) | | | | | | | |" % (_f(e["idle_before_w"], 3), _f(e["idle_vs_10_05_pct"])))
    print("\n## Verdicts\n")
    for h, v in s["verdicts"].items():
        print("- **%s**: %s" % (h, v))


if __name__ == "__main__":
    main()
