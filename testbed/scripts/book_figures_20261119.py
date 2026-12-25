#!/usr/bin/env python3
"""The book's result plots (advisor feedback, 2026-11-19: "ในเล่มไม่มีผล visualization, plot ใดเลย ... ทำเพิ่มหน่อย").

Every plotted value is read from the result file that the chapter-4 table was written from, and is checked against that
table *in the book* before anything is drawn: a value that does not match the book stops the script.  Nothing is typed in.

    python3 testbed/scripts/book_figures_20261119.py BOOK.docx OUTDIR      (the book: Documents/HeteroServe_รูปเล่ม.docx)

For each figure it writes OUTDIR/<name>.svg (matplotlib, text kept as text), <name>.png (the SVG rendered by headless
Chrome, which shapes Thai correctly; matplotlib alone mis-stacks Thai vowels and tone marks) and <name>.csv (the plotted
values, the figure's table view).  Sources are listed per figure in SOURCES below and in OUTDIR/sources.json.
"""
import csv, html, json, math, os, re, shutil, statistics, subprocess, sys, tempfile, zipfile

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.lines import Line2D                               # noqa: E402

ROOT = "/mnt/data/KMITL/Final/HeteroServe"
RES = os.path.join(ROOT, "testbed", "results")
DS = os.path.join(ROOT, "testbed", "dataset")

# ---- look: the dataviz reference palette (validated: node 4-slot set passes every gate on white; aqua and yellow are
#      under 3:1, so every series also carries a marker shape and a direct label, and the book's table is the table view)
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
NODE = {"laptop": ("แล็ปท็อป", BLUE, "o"), "pi5": ("Raspberry Pi 5", ORANGE, "s"),
        "jetson": ("Jetson Nano (GPU)", AQUA, "^"), "pi4": ("Raspberry Pi 4", YELLOW, "D")}
W = 5.51                                                          # 14 cm, the book's figure width
plt.rcParams.update({
    "svg.fonttype": "none", "font.family": ["Noto Sans", "Noto Sans Thai", "DejaVu Sans"], "font.size": 9.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "grid.linestyle": "-", "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "lines.linewidth": 1.6, "lines.markersize": 5.6, "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.9,
    "legend.frameon": False, "legend.fontsize": 9, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "axes.axisbelow": True})

SOURCES = {}
NOTES = []


def j(*p):
    return json.load(open(os.path.join(*p)))


def rnd(v, nd):
    """Both readings of a value rounded to nd places: Python's (half-even on the binary float) and half-up on the
    decimal the result file wrote.  The book was typed from the files' decimals."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(1).scaleb(-nd)
    return {("%%.%df" % nd) % v, str(Decimal(repr(v)).quantize(q, rounding=ROUND_HALF_UP))}


def half_up(v, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(v)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def fmt1(v):
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else "%.1f" % v


def thai_num(v, nd=1):
    s = ("%%.%df" % nd) % v
    a, _, b = s.partition(".")
    a = "{:,}".format(int(a)) if a.lstrip("-").isdigit() else a
    return a + ("." + b if b else "")


# ---- the book's own tables ----------------------------------------------------------------------------------------
class Book:
    def __init__(self, path):
        x = zipfile.ZipFile(path).read("word/document.xml").decode("utf8")
        body = x[x.find("<w:body>"):]
        self.els = [m.group(0) for m in re.finditer(r"<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>", body, re.S)]
        self.text = [re.sub("[\u200b\u2060]", "", html.unescape(re.sub(r"<[^>]+>", "", e))) for e in self.els]

    def table(self, caption_prefix):
        for i, t in enumerate(self.text):
            if t.startswith(caption_prefix + " ") and 'w:val="HSTableCaption"' in self.els[i]:
                for k in range(i + 1, i + 4):
                    if self.els[k].startswith("<w:tbl>"):
                        rows = re.findall(r"<w:tr[ >].*?</w:tr>", self.els[k], re.S)
                        return [[html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                                 for c in re.findall(r"<w:tc>.*?</w:tc>", r, re.S)] for r in rows]
        raise SystemExit("table %r not found in the book" % caption_prefix)

    def has(self, s):
        return any(s in t for t in self.text)


def check(cond, what):
    if not cond:
        raise SystemExit("MISMATCH with the book: " + what)


# ---- rendering ----------------------------------------------------------------------------------------------------
def chrome():
    for c in ("google-chrome", "google-chrome-stable", "chromium"):
        if shutil.which(c):
            return c
    raise SystemExit("no Chrome/Chromium for rendering the SVG")


def render(fig, out, name, rows, header):
    svg = os.path.join(out, name + ".svg")
    fig.savefig(svg)
    plt.close(fig)
    s = open(svg, encoding="utf8").read()
    m = re.search(r'<svg[^>]*width="([\d.]+)pt"[^>]*height="([\d.]+)pt"', s)
    wpx, hpx = float(m.group(1)) * 4 / 3, float(m.group(2)) * 4 / 3
    scale = 3300 / wpx                                              # ~600 dpi at the printed width, as the book's diagrams
    page = os.path.join(out, name + ".html")
    open(page, "w", encoding="utf8").write(
        '<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;background:#fff;overflow:hidden}'
        'img{display:block;width:%.3fpx;height:%.3fpx}</style></head><body><img src="%s.svg"></body></html>'
        % (wpx, hpx, name))
    png = os.path.join(out, name + ".png")
    with tempfile.TemporaryDirectory() as prof:
        r = subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                            "--user-data-dir=" + prof, "--force-device-scale-factor=%.6f" % scale,
                            "--window-size=%d,%d" % (math.ceil(wpx), math.ceil(hpx)), "--screenshot=" + png,
                            "file://" + os.path.abspath(page)], capture_output=True, text=True, timeout=120)
    if r.returncode or not os.path.exists(png):
        raise SystemExit("chrome failed for %s: %s" % (name, r.stderr[-400:]))
    os.remove(page)
    with open(os.path.join(out, name + ".csv"), "w", newline="", encoding="utf8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print("%-22s %s" % (name, png))


def label_right(ax, x, y, text, color=INK, dx=0.75, **kw):
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset fontsize", va="center", ha="left", color=color,
                fontsize=9, annotation_clip=False, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"), **kw)


def key(color, marker, line="-", hollow=False):
    return Line2D([], [], color=color, linestyle=line, marker=marker, markersize=6, markeredgewidth=1.2 if hollow else 0.9,
                  markerfacecolor="white" if hollow else color, markeredgecolor=color if hollow else "white")


# ---- the full evaluation (tables 4.4, 4.5 and section 4.5) --------------------------------------------------------
FE = {"tinyq3": "full_eval_tinyq3_fe4_20261020_20261021_111154", "tinyq40": "full_eval_tinyq40_fe4_20261020_20261021_101903",
      "tinyq4km": "full_eval_tinyq4km_fe4_20261020_20261021_082119", "tinyq6": "full_eval_tinyq6_fe4_20261020_20261021_120814",
      "tinyq8": "full_eval_tinyq8_fe4_20261020_20261021_091335", "q9b": "full_eval_q9b_fe4_20261020_20261021_062243",
      "nemo": "full_eval_nemo_fe4_20261020_20261021_045420",
      "q27bnc": "full_eval_q27bnc_fe4_20261021_20261021_170855", "moeq3": "full_eval_moeq3_fe4_20261020_20261021_022834",
      "moeq6b": "full_eval_moeq6b_fe4_20261021_20261021_131716"}
FE_LABEL = [("TinyLlama 1.1B Q3_K_M", "tinyq3"), ("TinyLlama 1.1B Q4_0", "tinyq40"), ("TinyLlama 1.1B Q4_K_M", "tinyq4km"),
            ("TinyLlama 1.1B Q6_K", "tinyq6"), ("TinyLlama 1.1B Q8_0", "tinyq8"), ("Qwen3.5-9B Q4_K_M", "q9b"),
            ("Mistral-Nemo 12B Q4_K_M", "nemo"), ("Qwen3.8-27B Q3_K_M", "q27bnc"),
            ("Qwen3-30B-A3B Q3_K_M", "moeq3"), ("Qwen3-30B-A3B Q6_K", "moeq6b")]
QUANTS = [("Q3_K_M", "tinyq3"), ("Q4_0", "tinyq40"), ("Q4_K_M", "tinyq4km"), ("Q6_K", "tinyq6"), ("Q8_0", "tinyq8")]


def fe_summary(k):
    return j(RES, FE[k], "summary.json")


def fig_single_node(book, out):
    """Table 4.4: each node serving TinyLlama alone (the full evaluation's single-node placements)."""
    t = book.table("ตาราง 4.4")
    check(t[0][1:5] == ["แล็ปท็อป", "Raspberry Pi 5", "Jetson Nano (GPU)", "Raspberry Pi 4"], "table 4.4's columns")
    vals = {n: [] for n in NODE}
    rows = []
    for (q, k), brow in zip(QUANTS, t[1:]):
        s = fe_summary(k)
        check(s["engine"]["assign"] == [["laptop", 22]], "%s engine is the laptop alone" % k)
        lap = s["engine"]["server_tpot"]["p50"]
        pi5 = s["boards"]["server_tpot"]["p50"] if s["boards"]["assign"] == [["pi5", 22]] else float("nan")
        jet, pi4 = s["jetsonalone"]["server_tpot"]["p50"], s["pi4alone"]["server_tpot"]["p50"]
        check(s["jetsonalone"]["assign"] == [["jetson", 22]] and s["pi4alone"]["assign"] == [["pi4", 22]], k + " alone")
        got = [fmt1(v) for v in (lap, pi5, jet, pi4)]
        check(brow[0] == q and brow[1:5] == got, "table 4.4 row %s: book %s, files %s" % (q, brow[1:5], got))
        for n, v in zip(NODE, (lap, pi5, jet, pi4)):
            vals[n].append(v)
        rows.append([q] + ["" if math.isnan(v) else round(v, 2) for v in (lap, pi5, jet, pi4)])
    fig, ax = plt.subplots(figsize=(W, 3.0), layout="constrained")
    x = list(range(len(QUANTS)))
    for n, (lab, col, mk) in NODE.items():
        ax.plot(x, vals[n], color=col, marker=mk, zorder=3)
        last = [i for i, v in enumerate(vals[n]) if not math.isnan(v)][-1]
        label_right(ax, last, vals[n][last], "%s  %s" % (lab, fmt1(vals[n][last])))
    ax.set_xticks(x, [q for q, _ in QUANTS])
    ax.set_xlim(-0.35, 5.75)
    ax.set_ylim(0, 330)
    ax.set_xlabel("ระดับ quantize ของ TinyLlama 1.1B (เรียงจากจำนวนบิตต่อน้ำหนักน้อยไปมาก)")
    ax.set_ylabel("เวลาต่อโทเคนของช่วง Decode, P50 (ms)")
    ax.spines["bottom"].set_bounds(-0.35, 4.35)
    render(fig, out, "fig4_1_single_node", rows, ["quant", "laptop_ms", "pi5_ms", "jetson_ms", "pi4_ms"])
    SOURCES["fig4_1_single_node"] = ["testbed/results/%s/summary.json" % FE[k] for _, k in QUANTS]


def fig_full_eval(book, out):
    """Table 4.6: each baseline's time and energy per token, as multiples of the planner's plan."""
    t = book.table("ตาราง 4.6")
    base = [("default", "แบ่งแบบตั้งต้นของ llama.cpp (ตามหน่วยความจำว่าง)", BLUE, "o"),
            ("even", "แบ่งเท่ากันทุกโหนด", ORANGE, "s"), ("boards", "บอร์ดอย่างเดียว (ไม่ใช้แล็ปท็อป)", AQUA, "^")]
    data, rows = [], []
    for (lab, k), brow in zip(FE_LABEL, t[1:]):
        s = fe_summary(k)
        e = s["engine"]
        p50, je = e["server_tpot"]["p50"], e["j_per_token_all_boards"]
        check(brow[0] == lab, "table 4.5 row %r" % brow[0])
        check(brow[2] == fmt1(p50) and brow[3] == "%.2f" % je, "%s planner P50/J: book %s, files %.1f/%.2f" % (lab, brow[2:4], p50, je))
        r = {}
        for col, (b, _, _, _) in zip(brow[4:7], base):
            if b in s:
                tr, er = s[b]["server_tpot"]["p50"] / p50, s[b]["j_per_token_all_boards"] / je
                pct = 100 * (1 - je / s[b]["j_per_token_all_boards"])
                # the book's ratio is either the files' own or the ratio of the table's 1-decimal P50s (e.g. TinyLlama
                # Q8_0's default: 2.345 from the files, 123.2 / 52.5 = 2.35 in the book); accept exactly those two
                r_disp = half_up(s[b]["server_tpot"]["p50"], 1) / half_up(p50, 1)
                m = re.match(r"([\d.]+)× / ([\d.]+)$", col)
                check(m and m.group(1) in (rnd(tr, 2) | rnd(r_disp, 2)) and m.group(2) in rnd(pct, 1),
                      "%s %s: book %r, files %.4f× (displayed %.4f×) / %.2f" % (lab, b, col, tr, r_disp, pct))
                if m.group(1) not in rnd(tr, 2):
                    NOTES.append("table 4.5 %s %s: the book's %s× is the ratio of the 1-decimal P50s; the files give %.4f×"
                                 % (lab, b, m.group(1), tr))
                r[b] = (tr, er)
            else:
                check(col == "–", "%s %s should be empty" % (lab, b))
        data.append((lab, r))
        rows.append([lab, round(p50, 2), round(je, 4)] + sum(([round(r[b][0], 4), round(r[b][1], 4)] if b in r else ["", ""]
                                                               for b, _, _, _ in base), []))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 4.0), sharey=True, layout="constrained")
    n = len(data)
    for ax, idx, title in ((a1, 0, "เวลาต่อโทเคน"), (a2, 1, "พลังงานต่อโทเคน")):
        ax.grid(False)
        ax.grid(True, axis="x")
        for i, (lab, r) in enumerate(data):
            y = n - 1 - i
            for b, _, col, mk in base:
                if b in r:
                    ax.plot([r[b][idx]], [y], marker=mk, color=col, linestyle="none", markersize=6.2, zorder=3)
        ax.axvline(1.0, color=INK2, linewidth=1.0, zorder=2)
        ax.axhline(n - 5 - 0.5, color=AXIS, linewidth=0.6)
        ax.set_xlim(0.85, 3.5)
        ax.set_xticks([1, 1.5, 2, 2.5, 3, 3.5], ["1", "1.5", "2", "2.5", "3", "3.5"])
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=4)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    a1.set_yticks(range(n), [lab for lab, _ in data][::-1], fontsize=8.6)
    a1.set_ylim(-0.6, n - 0.4)
    fig.supxlabel("เท่าของแผนของตัววางแผน (เส้นตั้งที่ 1 คือแผนของตัววางแผน; ยิ่งมากยิ่งแย่กว่า)", fontsize=9)
    fig.legend([key(col, mk, "none") for _, _, col, mk in base], ["แบ่งแบบตั้งต้นของ llama.cpp", "แบ่งเท่ากันทุกโหนด",
               "บอร์ดอย่างเดียว"], loc="outside upper center", ncol=3, fontsize=8.8, handletextpad=0.3, columnspacing=1.4)
    render(fig, out, "fig4_2_full_eval", rows,
           ["model", "planner_p50_ms", "planner_j_per_token"] + sum(([b + "_time_x", b + "_energy_x"] for b, _, _, _ in base), []))
    SOURCES["fig4_2_full_eval"] = ["testbed/results/%s/summary.json" % FE[k] for _, k in FE_LABEL]


def fig_accuracy(book, out):
    """Section 4.5: predicted against measured time per token, the evaluation's 48 placements."""
    pts = []
    for lab, k in FE_LABEL:
        acc = j(RES, FE[k], "score.json")["hypotheses"]["FE-ACC"]["placements"]
        for pl, p in acc.items():
            pts.append((lab, pl, p["predicted_ms"], p["measured_mean_ms"], p["err_pct"]))
    errs = [abs(p[4]) for p in pts]
    stats = (len(pts), round(statistics.median(errs), 1), max(errs), sum(e <= 5 for e in errs), sum(e <= 10 for e in errs))
    check(stats == (48, 3.8, 16.9, 33, 46), "section 4.5's statistics: files give %s" % (stats,))
    check(book.has("ค่ามัธยฐานร้อยละ 3.8 สูงสุดร้อยละ 16.9 อยู่ภายในร้อยละ 5 จำนวน 33 การวางงาน และภายในร้อยละ 10 จำนวน 46"),
          "section 4.5's sentence")
    fig, ax = plt.subplots(figsize=(W * 0.78, 3.7), layout="constrained")
    lo, hi = 25, 3600
    xs = [lo * (hi / lo) ** (i / 200) for i in range(201)]
    ax.fill_between(xs, [x / 1.1 for x in xs], [x / 0.9 for x in xs], color=BLUE, alpha=0.10, linewidth=0, zorder=1)
    ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=0.9, zorder=2)
    inn = [p for p in pts if abs(p[4]) <= 10]
    out_ = [p for p in pts if abs(p[4]) > 10]
    ax.plot([p[2] for p in inn], [p[3] for p in inn], "o", color=BLUE, markersize=5.2, zorder=3)
    ax.plot([p[2] for p in out_], [p[3] for p in out_], "D", color=ORANGE, markersize=6.2, zorder=4)
    names = {"tinyq8": "TinyLlama Q8_0 บน Pi 5", "q27bnc": "Qwen3.8-27B บนสามบอร์ด"}
    where = {"tinyq8": (260, 52), "q27bnc": (1700, 3150)}
    for lab, pl, pr, me, e in out_:
        k = [kk for ll, kk in FE_LABEL if ll == lab][0]
        ax.annotate("%s (%s%%)" % (names[k], ("%+.1f" % e).replace("-", "−")), (pr, me), xytext=where[k], fontsize=8.4,
                    color=INK, va="center", ha="right" if k == "q27bnc" else "left",
                    arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.7, shrinkA=2, shrinkB=4))
    ax.set_xscale("log"); ax.set_yscale("log")
    ticks = [30, 100, 300, 1000, 3000]
    ax.set_xticks(ticks, ["{:,}".format(t) for t in ticks]); ax.set_yticks(ticks, ["{:,}".format(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.grid(True, axis="both")
    ax.set_xlabel("เวลาต่อโทเคนที่ทำนายไว้ล่วงหน้า (ms)")
    ax.set_ylabel("เวลาต่อโทเคนที่วัดได้ (ms)")
    ax.text(33, 260, "แถบ: ภายใน ±10%\nของค่าที่วัดได้", fontsize=8.2, color=INK2, va="bottom")
    render(fig, out, "fig4_3_accuracy", [[a, b, c, d, e] for a, b, c, d, e in pts],
           ["model", "placement", "predicted_ms", "measured_mean_ms", "err_pct"])
    SOURCES["fig4_3_accuracy"] = ["testbed/results/%s/score.json (FE-ACC)" % FE[k] for _, k in FE_LABEL]


def fig_handoff(book, out):
    """Table 4.10: two users on the Pi 5 and Pi 4, Qwen3.5-9B; the hand-off's mean completion against the state's
    transfer rate, the registered model (pd4cross) and the measured arms."""
    t = book.table("ตาราง 4.10")
    st1 = j(RES, "pd_pd4cross_20261024_183506_score.json")["arms"]
    st2 = j(RES, "pd_pd4cross_20261024_185248_score.json")["arms"]
    reg = j(DS, "pd4cross_predictions_20261024.json")
    b = reg["base"]
    ho, nr, rp, t0, S = b["handoff_mean_done_s"], b["shared_nr_mean_done_s"], b["shared_mean_done_s"], b["t0_s"], b["state_bytes"]
    frame = 1514 / 1448
    check(abs(frame - reg["model"]["frame_factor"]) < 1e-5, "frame factor")
    xR = lambda r: S * 8 * frame / (r * 1e6)
    model = lambda r: ho + (xR(r) - t0) / 2
    bstar = S * 8 * frame / (t0 + 2 * (nr - ho)) / 1e6
    check(abs(bstar - reg["model"]["b_star_mbit"]) < 0.01, "B* %.3f vs registered %s" % (bstar, reg["model"]["b_star_mbit"]))
    for r in (43, 11):
        check(abs(model(r) - reg["hypotheses"]["PD4X-ACC"]["predicted"]["handoff@%d" % r]) < 0.002, "model at %d" % r)
    want = [("Pi 5 คนเดียว ไม่ repack", "%.2f" % st1["shared_nr"]["mean_done_s"]),
            ("Pi 5 คนเดียว repack", "%.2f" % st1["shared"]["mean_done_s"]),
            ("ส่งต่อ กิกะบิต", "%.2f" % st1["handoff"]["mean_done_s"]),
            ("ส่งต่อ 43 Mbit/s", "%.2f" % st2["handoff@43"]["mean_done_s"]),
            ("ส่งต่อ 11 Mbit/s", "%.2f" % st2["handoff@11"]["mean_done_s"])]
    for (arm, v), brow in zip(want, t[1:]):
        check(brow[0] == arm and brow[1] == v, "table 4.10 %s: book %s, files %s" % (arm, brow[:2], v))
    check(t[4][2] == "%.2f" % model(43) and t[5][2] == "%.2f" % model(11), "table 4.10 predictions")
    gig = 936.4                                                     # table 4.2: Pi 5 – Pi 4, the link the state crossed
    check(book.has("936.4"), "table 4.2's Pi 5 – Pi 4 link")
    meas = [(gig, st1["handoff"]["mean_done_s"]), (43, st2["handoff@43"]["mean_done_s"]), (11, st2["handoff@11"]["mean_done_s"])]
    fig, ax = plt.subplots(figsize=(W, 3.1), layout="constrained")
    rs = [5 * (1500 / 5) ** (i / 300) for i in range(301)]
    ax.plot(rs, [model(r) for r in rs], color=BLUE, linewidth=1.6, zorder=3)
    ax.plot([m[0] for m in meas], [m[1] for m in meas], "o", color=BLUE, markersize=6.2, zorder=4)
    ax.axhline(nr, color=ORANGE, linewidth=1.4, zorder=2)
    ax.axhline(rp, color=AQUA, linewidth=1.4, zorder=2)
    ax.axvline(bstar, color=MUTED, linewidth=0.8, zorder=1)
    ax.text(bstar * 1.06, 46.0, "จุดเปลี่ยน %.1f Mbit/s" % bstar, fontsize=8.4, color=INK2, va="bottom")
    ax.text(1450, nr + 0.8, "Pi 5 ทำงานคนเดียว ไม่ repack (%.1f s)" % nr, fontsize=8.4, color=INK, ha="right", va="bottom")
    ax.text(1450, rp - 0.8, "Pi 5 ทำงานคนเดียว repack (%.1f s)" % rp, fontsize=8.4, color=INK, ha="right", va="top")
    ax.legend([Line2D([], [], color=BLUE, linewidth=1.6), key(BLUE, "o", "none")],
              ["ส่งต่อ Prefill ไป Decode: แบบจำลองที่ลงทะเบียนไว้", "ส่งต่อ Prefill ไป Decode: ค่าที่วัดได้"],
              loc="upper right", fontsize=8.6, handlelength=2.2)
    ax.set_xscale("log")
    tk = [5, 10, 20, 50, 100, 200, 500, 1000]
    ax.set_xticks(tk, ["{:,}".format(v) for v in tk]); ax.minorticks_off()
    ax.set_xlim(5, 1500); ax.set_ylim(45, 88)
    ax.grid(True, axis="both")
    ax.set_xlabel("ความเร็วการส่งสถานะจาก Pi 5 ไป Pi 4 (Mbit/s, สเกลลอการิทึม)")
    ax.set_ylabel("เวลาเสร็จเฉลี่ยของผู้ใช้สองคน (s)")
    rows = [["model", round(r, 3), round(model(r), 3)] for r in (5, 11, 21.52, 43, 100, gig)] + \
           [["measured", r, v] for r, v in meas] + [["pi5_alone_no_repack", "", nr], ["pi5_alone_repack", "", rp]]
    render(fig, out, "fig4_4_handoff", rows, ["series", "rate_mbit", "mean_done_s"])
    SOURCES["fig4_4_handoff"] = ["testbed/results/pd_pd4cross_20261024_183506_score.json",
                                 "testbed/results/pd_pd4cross_20261024_185248_score.json",
                                 "testbed/dataset/pd4cross_predictions_20261024.json (the model)"]


def fig_ring(book, out):
    """Table 4.12: k laps of the ring (laptop + Pi 5, TinyLlama Q4_K_M)."""
    t = book.table("ตาราง 4.12")
    s = j(RES, "ring4_20261024_044045", "score.json")
    reg = j(DS, "ring4_predictions_20261024.json")
    ks = ["k1", "k2", "k3", "k4"]
    mean = [s["decode_ms_mean"][k] for k in ks]
    rnd = [s["decode_ms_by_round"][k] for k in ks]
    pred = [reg["layouts"][k]["predicted"]["rtt1"]["decode_ms"] for k in ks]
    for i, brow in enumerate(t[1:]):
        want = [str(i + 1), "%.2f" % mean[i], ", ".join("%.2f" % v for v in rnd[i]), "%.2f" % pred[i]]
        check(brow[:4] == want, "table 4.12 row %d: book %s, files %s" % (i + 1, brow[:4], want))
    slope = s["exploratory"]["per_lap_measured_ms"]
    fig, ax = plt.subplots(figsize=(W * 0.82, 2.8), layout="constrained")
    x = [1, 2, 3, 4]
    for i in range(4):
        ax.plot([x[i]] * 3, rnd[i], "o", color=BLUE, alpha=0.45, markersize=3.6, markeredgewidth=0, zorder=3)
    ax.plot(x, mean, "-o", color=BLUE, zorder=4)
    ax.plot(x, pred, "--", color=ORANGE, linewidth=1.3, zorder=2)
    ax.plot(x, pred, "o", color="white", markeredgecolor=ORANGE, markeredgewidth=1.3, markersize=5.6, zorder=3)
    label_right(ax, 4, mean[-1], "วัดได้: +%.2f ms ต่อรอบ" % slope)
    label_right(ax, 4, pred[-1], "ทำนาย: +%.2f ms ต่อรอบ" % s["exploratory"]["per_lap_predicted_ms"]["rtt1"])
    ax.set_xticks(x, ["1", "2", "3", "4"])
    ax.set_xlim(0.7, 6.2)
    ax.spines["bottom"].set_bounds(0.7, 4.3)
    ax.set_ylim(48, 66)
    ax.set_yticks([50, 55, 60, 65])
    ax.set_xlabel("จำนวนรอบของวงแหวนต่อโทเคน (k)")
    ax.set_ylabel("เวลาต่อโทเคนของช่วง Decode (ms)")
    ax.legend([key(BLUE, "o"), key(ORANGE, "o", "--", hollow=True)], ["วัดได้ (จุดจาง: แต่ละรอบการวัด)", "ค่าทำนาย"],
              loc="upper left", fontsize=8.6, handlelength=2.6)
    rows = [[i + 1, mean[i], rnd[i][0], rnd[i][1], rnd[i][2], pred[i]] for i in range(4)]
    render(fig, out, "fig4_5_ring", rows, ["k", "mean_ms", "round1_ms", "round2_ms", "round3_ms", "predicted_ms"])
    SOURCES["fig4_5_ring"] = ["testbed/results/ring4_20261024_044045/score.json", "testbed/dataset/ring4_predictions_20261024.json"]


def fig_head_link(book, out):
    """Table 4.14: the output head on the host (H) or on the Pi 4 (L) as the Pi 4's RPC link slows (ns4c)."""
    t = book.table("ตาราง 4.14")
    s = j(RES, "ns4c_20261024_095925", "score.json")
    arms = s["arms"] if "arms" in s else s
    get = lambda a: (arms[a]["mean_ms_per_token"], arms[a]["predicted"]["mean_ms_per_token"])
    rate = {"U": 934.0, "20": 20, "5": 5}                           # table 4.2: Pi 4 – laptop 934.0 Mbit/s (unshaped)
    check(book.has("934.0"), "table 4.2's Pi 4 – laptop link")
    for brow, kk in zip(t[1:4], ("U", "20", "5")):
        h, hp = get("H" + kk); l, lp = get("L" + kk)
        want = ["%.2f" % v for v in (h, hp, l, lp)]
        check(brow[1:5] == want, "table 4.14 %s: book %s, files %s" % (kk, brow[1:5], want))
    fig, ax = plt.subplots(figsize=(W, 3.0), layout="constrained")
    rows = []
    for arm, col, mk, name in (("H", BLUE, "o", "ส่วนหัวบนเครื่องหลัก (H)"), ("L", ORANGE, "s", "ส่วนหัวบน Pi 4 (L)")):
        xs = [rate[k] for k in ("5", "20", "U")]
        me = [get(arm + k)[0] for k in ("5", "20", "U")]
        pr = [get(arm + k)[1] for k in ("5", "20", "U")]
        ax.plot(xs, me, "-" + mk, color=col, zorder=4)
        ax.plot(xs, pr, "--", color=col, linewidth=1.1, zorder=3)
        ax.plot(xs, pr, mk, color="white", markeredgecolor=col, markeredgewidth=1.3, markersize=5.6, zorder=3)
        ax.annotate(name, (5, me[0] if arm == "L" else pr[0]), xytext=(0.7, 0.2) if arm == "L" else (0.3, -3.6),
                    textcoords="offset fontsize", fontsize=8.6, color=INK)
        rows += [[arm, x, m, p] for x, m, p in zip(xs, me, pr)]
    ax.set_xscale("log")
    ax.set_xticks([5, 20, 100, 934], ["5", "20", "100", "ไม่จำกัด (934)"]); ax.minorticks_off()
    ax.set_xlim(4, 1300); ax.set_ylim(0, 400)
    ax.grid(True, axis="both")
    ax.set_xlabel("ความเร็วลิงก์ RPC ระหว่างแล็ปท็อปกับ Pi 4 (Mbit/s, สเกลลอการิทึม)")
    ax.set_ylabel("เวลาต่อโทเคน (ms)")
    ax.legend([key(INK2, "o"), key(INK2, "o", "--", hollow=True)], ["วัดได้", "ค่าทำนาย"], loc="upper right", fontsize=8.6,
              handlelength=2.6)
    render(fig, out, "fig4_6_head_link", rows, ["head", "link_mbit", "measured_ms", "predicted_ms"])
    SOURCES["fig4_6_head_link"] = ["testbed/results/ns4c_20261024_095925/score.json"]


def fig_depth(book, out):
    """Section 4.12.6 (table 4.17's first step): each node's time per token against the context's depth (lc4charb)."""
    s = j(RES, "lc4charb_20261024_065032", "score.json")["benches"]
    for n, want in (("lap", "แล็ปท็อป 25.3"), ("pi5", "Pi 5 24.6")):
        check(book.has(want) and "%.1f" % s[n]["slope_ms_per_1k"] == want.split()[-1], "slope " + want)
    check(book.has("เพิ่มเพียง 3.5 มิลลิวินาที") and "%.1f" % s["jet"]["slope_ms_per_1k"] == "3.5", "the Jetson's slope")
    check(book.has("(121.5 เทียบกับ 232.6 มิลลิวินาที)") and "%.1f" % s["jet"]["ms_per_token_by_depth"]["8192"] == "121.5"
          and "%.1f" % s["lap"]["ms_per_token_by_depth"]["8192"] == "232.6", "8,192 tokens")
    depth = [0, 2048, 4096, 8192]
    fig, ax = plt.subplots(figsize=(W, 3.0), layout="constrained")
    rows, handles, names = [], [], []
    for k_, node, name in (("lap", "laptop", "แล็ปท็อป (CPU)"), ("pi5", "pi5", "Raspberry Pi 5 (CPU)"),
                           ("jet", "jetson", "Jetson Nano (GPU)")):
        _, col, mk = NODE[node]
        ys = [s[k_]["ms_per_token_by_depth"][str(d)] for d in depth]
        ax.plot(depth, ys, "-" + mk, color=col, zorder=3)
        handles.append(key(col, mk)); names.append("%s: +%.1f ms ต่อบริบท 1,000 โทเคน" % (name, s[k_]["slope_ms_per_1k"]))
        rows += [[node, d, y] for d, y in zip(depth, ys)]
    ax.legend(handles, names, loc="upper left", fontsize=8.6, handlelength=2.2)
    ax.set_xticks(depth, ["0", "2,048", "4,096", "8,192"])
    ax.set_xlim(-300, 8500)
    ax.set_ylim(0, 270)
    ax.set_xlabel("ความลึกของบริบท (โทเคน)")
    ax.set_ylabel("เวลาต่อโทเคนของช่วง Decode (ms)")
    render(fig, out, "fig4_7_depth", rows, ["node", "depth_tokens", "ms_per_token"])
    SOURCES["fig4_7_depth"] = ["testbed/results/lc4charb_20261024_065032/score.json"]


def fig_mtp(book, out):
    """Tables 4.31 and 4.33: MTP 1's speed-up per prompt against E, the tokens each check yields; the check-cost model
    is speed-up = E / E*, E* the plan's break-even."""
    sp11 = j(RES, "sp11_20261104_053515", "score.json")["plans"]
    sp12 = j(RES, "sp12_20261105_001012", "score.json")["plans"]
    plans = [("Q5", sp11["Q5"], "Qwen3.5-9B แผน P5", BLUE, "o"), ("Q6", sp11["Q6"], "Qwen3.5-9B แผน P6", ORANGE, "s"),
             ("Q35", sp12["Q35"], "Qwen3.6-35B-A3B สี่โหนด", AQUA, "^")]
    reg = {"Q5": j(DS, "sp11_predictions_20261104.json")["predictions"]["Q5"]["E_breakeven"],
           "Q6": j(DS, "sp11_predictions_20261104.json")["predictions"]["Q6"]["E_breakeven"],
           "Q35": j(DS, "sp12_predictions_20261104.json")["predictions"]["Q35"]["E_breakeven"]}
    t31, t33 = book.table("ตาราง 4.31"), book.table("ตาราง 4.33")
    brows = {"Q5": t31[1], "Q6": t31[2], "Q35": t33[1]}
    fig, ax = plt.subplots(figsize=(W, 3.2), layout="constrained")
    rows, handles, names = [], [], []
    for key_, p, name, col, mk in plans:
        pr = p["prompts"]
        check(len(pr) == 12 and p["complete"], key_ + " has 12 prompts")
        sp = [v["speedup"] for v in pr.values()]; E = [v["E"] for v in pr.values()]
        estar = reg[key_]
        check(all(abs(v["E"] / estar - v["model_at_E"]) < 2e-3 for v in pr.values()), key_ + ": model = E/E*")
        gm = math.exp(sum(math.log(v) for v in sp) / len(sp))
        b = brows[key_]
        lo, hi = b[1].replace(" เท่า", "").split("–")
        check(lo in rnd(min(sp), 3) and hi in rnd(max(sp), 3) and b[2] in rnd(gm, 3), "%s speed-up %s / %s" % (key_, b[1], b[2]))
        m = re.match(r"([\d.]+)–([\d.]+) \(([\d.]+)\)", b[4])
        check(m and m.group(1) in rnd(min(E), 2) and m.group(2) in rnd(max(E), 2) and m.group(3) in rnd(estar, 3),
              "%s E column %r" % (key_, b[4]))
        ax.plot(E, sp, mk, color=col, markersize=6.0, zorder=4, alpha=0.95)
        xs = [1.45, 2.05]
        ax.plot(xs, [x / estar for x in xs], color=col, linewidth=1.2, zorder=3)
        handles.append(key(col, mk)); names.append("%s (E* = %.3f)" % (name, estar))
        rows += [[key_, k, v["E"], v["speedup"], v["model_at_E"]] for k, v in pr.items()]
    ax.axhline(1.0, color=INK2, linewidth=0.9, zorder=2)
    ax.text(2.045, 0.994, "ไม่ใช้การคาดเดา = 1", fontsize=8.2, color=INK2, ha="right", va="top")
    ax.legend(handles, names, loc="upper left", fontsize=8.6, handlelength=2.2)
    ax.set_xlim(1.45, 2.05)
    ax.set_xticks([1.5, 1.6, 1.7, 1.8, 1.9, 2.0])
    ax.set_ylim(0.85, 1.42)
    ax.grid(True, axis="both")
    ax.set_xlabel("จำนวนโทเคนที่ได้ต่อรอบการตรวจ (E)")
    ax.set_ylabel("ความเร็วที่เพิ่มของ MTP 1 (เท่า)")
    ax.text(2.045, 0.87, "จุด: 12 พรอมต์ของแต่ละแผน\nเส้น: ตัวแบบ ความเร็วที่เพิ่ม = E / E*", fontsize=8.2, color=INK2,
            ha="right", va="bottom")
    render(fig, out, "fig4_8_mtp", rows, ["plan", "prompt", "E", "speedup", "model_at_E"])
    SOURCES["fig4_8_mtp"] = ["testbed/results/sp11_20261104_053515/score.json", "testbed/results/sp12_20261105_001012/score.json"]


def main(book_path, out):
    os.makedirs(out, exist_ok=True)
    book = Book(book_path)
    for f in (fig_single_node, fig_full_eval, fig_accuracy, fig_handoff, fig_ring, fig_head_link, fig_depth, fig_mtp):
        f(book, out)
    json.dump({"sources": SOURCES, "notes": NOTES}, open(os.path.join(out, "sources.json"), "w"), indent=1, ensure_ascii=False)
    for n in NOTES:
        print("NOTE", n)
    print("all values matched the book's tables")


if __name__ == "__main__":
    main(*sys.argv[1:])
