"""Build the ECE 661 Project 6 poster as HTML with inline SVG charts; Chrome prints it to PDF.
Numbers are copied from the committed result files (see SOURCES at the bottom)."""

NAVY, ROYAL, COPPER = "#012169", "#00539B", "#C84E00"
MAGNOLIA, DANDELION, HATTERAS = "#1D6363", "#FFD960", "#E2E6ED"
WHISPER, CAST, GRAPHITE, GRANITE, LIMESTONE = "#F3F2F1", "#262626", "#666666", "#B5B5B5", "#E5E5E5"
W = 852  # column width in pt (40 in page, 1.15 in margins, 1.1 in gutters)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=18, color=CAST, anchor="start", weight=400, italic=False, extra=""):
    style = "font-style:italic;" if italic else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}" style="{style}" {extra}>{esc(s)}</text>')


def line(x1, y1, x2, y2, color=LIMESTONE, w=1.2):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{w}"/>'


def svg(h, body, label):
    return (f'<svg viewBox="0 0 {W} {h}" width="100%" role="img" aria-label="{esc(label)}" '
            f'xmlns="http://www.w3.org/2000/svg" font-family="Open Sans">{body}</svg>')


def signed(v, nd=3):
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.{nd}f}"


# ---------------------------------------------------------------- Exps 1-2: loss change vs temperature
def chart_temperature():
    H, L, R, T, B = 196, 92, 24, 12, 64
    ts = ["1", "2", "4", "8"]
    eff = ["2.4 tokens", "44 tokens", "24,210", "45,752"]
    m1 = [-0.038, 0.078, 0.026, 0.022]   # 1M: Exp 1 (T=1) and Exp 2 means minus lambda=0
    m3 = [-0.052, 0.092, 0.072, 0.013]   # 3M
    s1 = [0.025, 0.014, 0.012, 0.022]    # SD over seeds of the paired difference (same seed, minus lambda = 0)
    s3 = [0.020, 0.091, 0.011, 0.036]
    lo, hi = -0.08, 0.12
    px = lambda i: L + 120 + i * (W - L - R - 160) / 3
    py = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    b = []
    for v in (-0.05, 0.05, 0.10):
        b.append(line(L, py(v), W - R, py(v)))
        b.append(text(L - 12, py(v) + 6, signed(v, 2), 17, GRAPHITE, "end"))
    b.append(line(L, py(0), W - R, py(0), GRAPHITE, 2))
    b.append(text(L - 12, py(0) + 6, "0", 17, GRAPHITE, "end"))
    b.append(text(px(3) - 40, py(0) + 24, "hard labels (λ = 0)", 16, GRAPHITE, "end", italic=True))
    b.append(text(L - 12, H - B + 52, "spread:", 15, GRAPHITE, "end", italic=True))
    for i in range(4):
        b.append(text(px(i), H - B + 28, f"T = {ts[i]}", 18, CAST, "middle", 600))
        b.append(text(px(i), H - B + 52, eff[i], 16, GRAPHITE, "middle"))
    for ys, sds, c, dx in ((m1, s1, ROYAL, -7), (m3, s3, COPPER, 7)):
        for i, (v, sd) in enumerate(zip(ys, sds)):  # whiskers, clipped to the plot with a caret where cut
            x = px(i) + dx
            top, bot = min(v + sd, hi), max(v - sd, lo)
            b.append(line(x, py(top), x, py(bot), c, 1.8))
            for e, cut in ((top, v + sd > hi), (bot, v - sd < lo)):
                if cut:
                    tip = py(e) - 6 if e == top else py(e) + 6
                    b.append(f'<path d="M{x - 5:.1f},{py(e):.1f} L{x:.1f},{tip:.1f} L{x + 5:.1f},{py(e):.1f} Z" fill="{c}"/>')
                else:
                    b.append(line(x - 5, py(e), x + 5, py(e), c, 1.8))
        pts = " ".join(f"{px(i) + dx:.1f},{py(v):.1f}" for i, v in enumerate(ys))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3"/>')
        for i, v in enumerate(ys):
            b.append(f'<circle cx="{px(i) + dx:.1f}" cy="{py(v):.1f}" r="7" fill="{c}" stroke="#fff" stroke-width="2"/>')
    b.append(text(px(0) - 24, py(m1[0]) - 4, "−0.038", 17, CAST, "end", 600))
    b.append(text(px(0) - 24, py(m3[0]) + 18, "−0.052", 17, CAST, "end", 600))
    for k, (lab, c) in enumerate((("1M student", ROYAL), ("3M student", COPPER))):
        yy = T + 14 + k * 26
        b.append(line(L + 8, yy, L + 40, yy, c, 3))
        b.append(f'<circle cx="{L + 24}" cy="{yy}" r="6" fill="{c}" stroke="#fff" stroke-width="2"/>')
        b.append(text(L + 48, yy + 6, lab, 17, CAST, weight=600))
    return svg(H, "".join(b), "Change in validation loss against hard labels for temperatures 1, 2, 4 and 8")


# ---------------------------------------------------------------- Exps 4-5: paired differences
def chart_controls():
    rows = [("Exp 4 · 3M student, weak 1M teacher", None, None),
            ("weak-teacher KD", -0.012, 0.035),
            ("uniform label smoothing (ε = 0.1)", 0.1031, 0.0173),
            ("Exp 5 · 1M student, 33M teacher", None, None),
            ("classical KD", -0.0448, 0.0040),
            ("DKD (TCKD + 4 × NCKD)", -0.0347, 0.0061),
            ("TCKD only", 0.0133, 0.0357),
            ("NCKD only", 0.0181, 0.0302)]
    rh, top = 26, 4
    H = top + rh * len(rows) + 66
    L, R = 330, 772
    lo, hi = -0.07, 0.14
    px = lambda v: L + (v - lo) / (hi - lo) * (R - L)
    b = []
    yb = top + rh * len(rows)
    for v in (-0.05, 0.05, 0.10):
        b.append(line(px(v), top, px(v), yb))
        b.append(text(px(v), yb + 26, signed(v, 2), 16, GRAPHITE, "middle"))
    b.append(text(px(0), yb + 26, "0", 16, GRAPHITE, "middle"))
    for k, (name, v, sd) in enumerate(rows):
        y = top + k * rh + rh / 2
        if v is None:
            b.append(text(0, y + 8, name, 17, NAVY, weight=700))
            continue
        b.append(text(L - 14, y + 6, name, 17, CAST, "end"))
        x0, x1 = px(0), px(v)
        bh, r = 18, 4
        if v >= 0:
            d = (f"M{x0:.1f},{y - bh / 2:.1f} H{x1 - r:.1f} Q{x1:.1f},{y - bh / 2:.1f} {x1:.1f},{y - bh / 2 + r:.1f} "
                 f"V{y + bh / 2 - r:.1f} Q{x1:.1f},{y + bh / 2:.1f} {x1 - r:.1f},{y + bh / 2:.1f} H{x0:.1f} Z")
        else:
            d = (f"M{x0:.1f},{y - bh / 2:.1f} H{x1 + r:.1f} Q{x1:.1f},{y - bh / 2:.1f} {x1:.1f},{y - bh / 2 + r:.1f} "
                 f"V{y + bh / 2 - r:.1f} Q{x1:.1f},{y + bh / 2:.1f} {x1 + r:.1f},{y + bh / 2:.1f} H{x0:.1f} Z")
        b.append(f'<path d="{d}" fill="{ROYAL}"/>')
        a, c = px(v - sd), px(v + sd)
        b.append(line(a, y, c, y, CAST, 1.6))
        b.append(line(a, y - 6, a, y + 6, CAST, 1.6))
        b.append(line(c, y - 6, c, y + 6, CAST, 1.6))
        b.append(text(W, y + 6, signed(v), 17, CAST, "end", 600))
    b.append(line(px(0), top, px(0), yb, GRAPHITE, 2))
    b.append(text(px(0), yb + 52, "hard labels (λ = 0)", 16, GRAPHITE, "middle", italic=True))
    return svg(H, "".join(b), "Paired change in validation loss against hard labels for Experiments 4 and 5")


# ---------------------------------------------------------------- Exp 3: dog log-probability number line
def chart_dog():
    H, L, R, ya = 170, 24, 828, 84
    lo, hi = -22, 0
    px = lambda v: L + (v - lo) / (hi - lo) * (R - L)
    b = [line(L, ya, R, ya, GRAPHITE, 2)]
    for v in (-20, -15, -10, -5, 0):
        b.append(line(px(v), ya - 6, px(v), ya + 6, GRAPHITE, 1.5))
        b.append(text(px(v), ya + 30, "0" if v == 0 else f"−{-v}", 16, GRAPHITE, "middle"))
    pts = [(-20.35, GRAPHITE, 9), (-5.99, ROYAL, 12), (-2.39, GRAPHITE, 9), (-1.12, GRAPHITE, 9)]
    # bracket for the gain from soft labels
    yb = ya - 34
    b.append(f'<path d="M{px(-20.35):.1f},{yb + 10:.1f} V{yb:.1f} H{px(-5.99):.1f} V{yb + 10:.1f}" fill="none" '
             f'stroke="{ROYAL}" stroke-width="2"/>')
    b.append(text((px(-20.35) + px(-5.99)) / 2, yb - 12, "soft labels alone close 80% of the gap", 22, ROYAL,
                  "middle", 700))
    for v, c, r in pts:
        b.append(f'<circle cx="{px(v):.1f}" cy="{ya}" r="{r}" fill="{c}" stroke="#fff" stroke-width="2.5"/>')
    yl = ya + 52
    b.append(text(px(-20.35), yl, "hard labels only: −20.4", 17, CAST, "start", 600))
    b.append(text(px(-5.99) + 10, yl, "distilled: −6.0", 17, ROYAL, "end", 700))
    sub = dict(size=15.5, color=GRAPHITE)
    b.append(text(px(-20.35), yl + 24, "top guess a dog: 0.0%", anchor="start", **sub))
    b.append(text(px(-5.99) + 10, yl + 24, "top guess a dog: 0.3%", anchor="end", **sub))
    b.append(text(R, yl + 24, "top guess a dog: 51.8%", anchor="end", **sub))
    b.append(text(px(-1.12) + 30, ya - 22, "top guess a dog: 74.0%", anchor="end", **sub))
    b.append(text(R, yl, "saw dogs: −2.4", 17, CAST, "end", 600))
    b.append(text(px(-1.12) + 30, ya - 44, "33M teacher: −1.1", 17, CAST, "end", 600))
    return svg(H, "".join(b), "Mean log-probability of the dog token for four models")


# ---------------------------------------------------------------- Exps 6-7: loss vs story score
def chart_scatter():
    H, L, R, T, B = 400, 96, 24, 18, 76
    xlo, xhi, ylo, yhi = 1.98, 2.56, 0.8, 3.6
    px = lambda v: L + (v - xlo) / (xhi - xlo) * (W - L - R)
    py = lambda v: T + (yhi - v) / (yhi - ylo) * (H - T - B)
    base = (2.061, 2.508)
    b = []
    # region that would beat the no-teacher student on both measures
    b.append(f'<rect x="{L}" y="{T}" width="{px(base[0]) - L:.1f}" height="{py(base[1]) - T:.1f}" fill="{HATTERAS}"/>')
    for v in (2.0, 2.1, 2.2, 2.3, 2.4, 2.5):
        b.append(line(px(v), T, px(v), H - B))
        b.append(text(px(v), H - B + 28, f"{v:.1f}", 16, GRAPHITE, "middle"))
    for v in (1, 2, 3):
        b.append(line(L, py(v), W - R, py(v)))
        b.append(text(L - 12, py(v) + 6, str(v), 16, GRAPHITE, "end"))
    b.append(line(px(base[0]), T, px(base[0]), H - B, GRAPHITE, 1.4))
    b.append(line(L, py(base[1]), W - R, py(base[1]), GRAPHITE, 1.4))
    b.append(text((L + W - R) / 2, H - 16, "validation loss, nats  (← better)", 17, CAST, "middle", 600))
    b.append(f'<text transform="translate(26,{(T + H - B) / 2:.1f}) rotate(-90)" font-size="17" fill="{CAST}" '
             f'text-anchor="middle" font-weight="600">story score, 1–10  (better →)</text>')
    b.append(text(W - R - 8, T + 24, "33M teacher: 6.76 (off scale)", 16, GRAPHITE, "end", italic=True))
    # points: (x, y, kind, label, dx, dy, anchor, loss SD, story SD); SDs are over the 3 seeds
    pts = [
        (2.061, 2.508, "base", "no teacher", -14, -12, "end", 0.0073, 0.186),
        (2.016, 2.295, "e7", "forward KL", 0, 36, "middle", 0.0101, 0.012),
        (2.223, 3.055, "e7", "reverse KL", 15, -12, "start", 0.0162, 0.090),
        (2.152, 3.368, "e7", "on-policy (with/without warmup)", 15, -14, "start", 0.0107, 0.110),
        (2.157, 3.305, "e7", "", 0, 0, "start", 0.0131, 0.072),
        (2.086, 2.358, "e6", "", 0, 0, "start", 0.0553, 0.118),   # top-10 + bucket
        (2.079, 2.270, "e6", "", 0, 0, "start", 0.0299, 0.053),   # full NCKD
        (2.069, 2.218, "e6", "", 0, 0, "start", 0.0008, 0.065),   # top-100 + bucket
        (2.188, 1.445, "e6o", "top-100 renormalized", 16, 6, "start", 0.0228, 0.096),
        (2.417, 1.215, "e6o", "top-10 renormalized", 0, 34, "middle", 0.0081, 0.052),
    ]
    whisk = {"base": CAST, "e7": ROYAL, "e6": COPPER, "e6o": COPPER}
    for x, y, kind, *_, sx, sy in pts:
        c = whisk[kind]
        b.append(line(px(x - sx), py(y), px(x + sx), py(y), c, 1.6))
        b.append(line(px(x), py(y - sy), px(x), py(y + sy), c, 1.6))
    for x, y, kind, *_ in pts:
        cx, cy = px(x), py(y)
        if kind == "base":
            b.append(f'<rect x="{cx - 9:.1f}" y="{cy - 9:.1f}" width="18" height="18" fill="{CAST}" '
                     f'stroke="#fff" stroke-width="2.5"/>')
        elif kind == "e7":
            b.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="9" fill="{ROYAL}" stroke="#fff" stroke-width="2.5"/>')
        else:
            h = 9 if kind == "e6" else 12
            d = f"M{cx:.1f},{cy - h:.1f} L{cx + h:.1f},{cy:.1f} L{cx:.1f},{cy + h:.1f} L{cx - h:.1f},{cy:.1f} Z"
            fill = COPPER if kind == "e6" else "#fff"
            b.append(f'<path d="{d}" fill="{fill}" stroke="{COPPER if kind == "e6o" else "#fff"}" '
                     f'stroke-width="{3 if kind == "e6o" else 2.5}"/>')
    # The three Exp 6 diamonds sit within 0.02 nats of each other: label each one from a stack to their right.
    for (x, y), ly, lab in (((2.086, 2.358), 2.44, "top-10 + bucket"), ((2.079, 2.270), 2.22, "full NCKD"),
                            ((2.069, 2.218), 2.00, "top-100 + bucket")):
        lx = px(2.125)
        b.append(line(px(x) + 6, py(y), lx - 6, py(ly) - 6, GRANITE, 1.2))
        b.append(text(lx, py(ly), lab, 16, CAST, "start", 600,
                      extra='stroke="#fff" stroke-width="5" stroke-linejoin="round" paint-order="stroke"'))
    for x, y, kind, lab, dx, dy, anc, *_ in pts:
        if lab:
            b.append(text(px(x) + dx, py(y) + dy, lab, 17, CAST, anc, 600,
                          extra='stroke="#fff" stroke-width="5" stroke-linejoin="round" paint-order="stroke"'))
    return svg(H, "".join(b), "Validation loss against story score for every arm of Experiments 6 and 7")


def marker(kind):
    if kind == "e7":
        s = f'<circle cx="11" cy="11" r="8" fill="{ROYAL}"/>'
    elif kind == "e6":
        s = f'<path d="M11,1 L21,11 L11,21 L1,11 Z" fill="{COPPER}"/>'
    elif kind == "e6o":
        s = f'<path d="M11,2.5 L19.5,11 L11,19.5 L2.5,11 Z" fill="#fff" stroke="{COPPER}" stroke-width="2.5"/>'
    else:
        s = f'<rect x="3" y="3" width="16" height="16" fill="{CAST}"/>'
    return f'<svg class="mk" viewBox="0 0 22 22" width="17pt" height="17pt">{s}</svg>'


# ---------------------------------------------------------------- page
SCORE = [
    ("1", "Soft labels beat hard labels [1]", "Partly", "0.04–0.05 nats better on 6/6 seed pairs, at 3.8–7.1× the compute"),
    ("2", "A moderate temperature suits a small student [1]", "No", "T = 1 is best in 6/6 groups; T = 2 is worst in 5/6"),
    ("3", "A student can learn a class it never saw [1]", "Yes", "Soft labels close 80% of the dog log-probability gap"),
    ("4", "A weaker teacher still helps [2]", "No", "0.012 nats, a third of seed noise; label smoothing hurts"),
    ("5", "Decoupled KD beats classical KD [3]", "No", "DKD is 0.010 nats worse; each term alone is worse still"),
    ("6", "A small top-k set suffices [4]", "Partly", "Top-10 + one bucket matches full NCKD’s stories; renormalized, word salad"),
    ("7", "Reverse KL and on-policy training beat forward KL [5, 6]", "Partly", "Worse loss, better stories at T = 1; on-policy beats reverse KL on data"),
]
VCLASS = {"Yes": "yes", "Partly": "partly", "No": "no"}

rows = "\n".join(
    f'<tr><td class="num">{n}</td><td>{esc(c)}</td><td class="v {VCLASS[v]}">{v}</td><td>{esc(f)}</td></tr>'
    for n, c, v, f in SCORE)

HTML = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Distillation Findings Poster</title>
<link rel="stylesheet" href="fonts/fonts.css">
<style>
@page {{ size: 40in 22.5in; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: #fff; }}
body {{ width: 40in; height: 22.5in; overflow: hidden; font-family: 'Open Sans', Arial, sans-serif;
  color: {CAST}; font-size: 21pt; line-height: 1.28; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
.page {{ padding: 0.62in 1.15in 0.5in; height: 22.5in; display: flex; flex-direction: column; }}
header {{ display: flex; justify-content: space-between; align-items: flex-start; }}
h1 {{ font-family: 'EB Garamond', Georgia, serif; font-weight: 600; font-size: 66pt; line-height: 1.02;
  color: {NAVY}; margin: 0; letter-spacing: -0.3pt; }}
.authors {{ font-size: 25pt; margin-top: 0.16in; color: {CAST}; }}
.authors .aff {{ color: {GRAPHITE}; font-size: 21pt; margin-left: 0.25in; }}
.logo {{ height: 1.45in; margin-top: 0; }}
.headline {{ background: {NAVY}; color: #fff; border-radius: 10pt; padding: 0.24in 0.4in; margin: 0.22in 0 0.28in;
  font-size: 31pt; line-height: 1.3; font-weight: 600; }}
.headline b {{ color: {DANDELION}; font-weight: 700; }}
.cols {{ display: grid; grid-template-columns: repeat(3, 1fr); column-gap: 1.1in; flex: 1; min-height: 0; }}
.col {{ display: flex; flex-direction: column; min-height: 0; }}
section {{ margin-bottom: 0.2in; }}
h2 {{ font-family: 'EB Garamond', Georgia, serif; font-weight: 600; font-size: 40pt; line-height: 1.05; color: {NAVY};
  margin: 0 0 0.05in; }}
.desc {{ font-size: 18.5pt; color: {GRAPHITE}; margin: 0 0 0.14in; line-height: 1.3; }}
p {{ margin: 0 0 0.12in; }}
h3 {{ font-size: 20pt; font-weight: 700; color: {NAVY}; margin: 0.1in 0 0.02in; }}
.note {{ font-size: 16pt; color: {GRAPHITE}; line-height: 1.3; margin: 0.02in 0 0.08in; }}
table.score {{ width: 100%; border-collapse: collapse; font-size: 19pt; line-height: 1.25; }}
.score th {{ text-align: left; font-size: 16.5pt; color: {GRAPHITE}; font-weight: 600; padding: 0 8pt 6pt;
  border-bottom: 2pt solid {NAVY}; }}
.score td {{ padding: 7.5pt 8pt; border-bottom: 1pt solid {LIMESTONE}; vertical-align: middle; }}
.score td.num {{ font-weight: 700; color: {NAVY}; text-align: center; padding-left: 2pt; padding-right: 2pt; }}
.score td.v {{ font-weight: 700; text-align: center; border-bottom: 3pt solid #fff; }}
.v.yes {{ background: {MAGNOLIA}; color: #fff; }}
.v.partly {{ background: {DANDELION}; color: {CAST}; }}
.v.no {{ background: {LIMESTONE}; color: {CAST}; }}
.flow {{ display: flex; align-items: stretch; gap: 0; margin: 0.06in 0 0.1in; }}
.box {{ border-radius: 9pt; padding: 0.12in 0.16in; color: #fff; flex: 0 0 34%; }}
.box b {{ display: block; font-size: 21pt; }}
.box span {{ font-size: 17pt; line-height: 1.25; display: block; opacity: 0.95; }}
.arrow {{ flex: 1; display: flex; flex-direction: column; justify-content: center; align-items: center;
  font-size: 16.5pt; color: {GRAPHITE}; text-align: center; line-height: 1.2; padding: 0 0.08in; }}
.arrow svg {{ width: 100%; height: 0.3in; }}
.eq {{ font-family: 'EB Garamond', Georgia, serif; font-size: 34pt; text-align: center; color: {NAVY};
  margin: 0.08in 0 0.06in; }}
.eq i {{ font-style: italic; }}
.knobs {{ display: grid; grid-template-columns: auto 1fr; column-gap: 0.14in; row-gap: 2pt; font-size: 18pt;
  line-height: 1.25; margin-bottom: 0.12in; }}
.knobs .k {{ font-family: 'EB Garamond', Georgia, serif; font-size: 22pt; color: {NAVY}; text-align: right; }}
.measures {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.18in; }}
.measure {{ background: {WHISPER}; border-radius: 9pt; padding: 0.12in 0.16in; font-size: 18pt; line-height: 1.28; }}
.measure b {{ color: {NAVY}; display: block; font-size: 19.5pt; }}
.figtitle {{ font-size: 19pt; font-weight: 700; color: {CAST}; margin: 0.06in 0 0.02in; }}
.legend {{ font-size: 17pt; line-height: 1.3; color: {CAST}; display: flex; flex-wrap: wrap; column-gap: 0.25in;
  margin: 0 0 0.1in; }}
.legend .mk {{ vertical-align: -3pt; margin-right: 4pt; }}
.hero {{ display: flex; align-items: center; gap: 0.2in; margin: 0.02in 0 0.02in; }}
.hero .n {{ font-family: 'EB Garamond', Georgia, serif; font-weight: 600; font-size: 92pt; line-height: 0.9;
  color: {ROYAL}; }}
.hero .t {{ font-size: 21pt; line-height: 1.28; }}
blockquote {{ margin: 0.04in 0 0; padding: 0.12in 0.2in; background: {WHISPER}; border-radius: 9pt; }}
blockquote q {{ font-family: 'EB Garamond', Georgia, serif; font-size: 28pt; font-style: italic; color: {NAVY};
  line-height: 1.2; display: block; }}
blockquote span {{ font-size: 16.5pt; color: {GRAPHITE}; display: block; margin-top: 3pt; line-height: 1.25; }}
.samples {{ background: {WHISPER}; border-radius: 9pt; padding: 0.14in 0.2in; font-size: 18pt; line-height: 1.28;
  margin-bottom: 0.12in; }}
.samples .pr {{ color: {GRAPHITE}; font-style: italic; margin-bottom: 4pt; }}
.samples .row {{ display: grid; grid-template-columns: 2.05in 1fr; column-gap: 0.14in; margin-top: 6pt; }}
.samples .lab {{ font-weight: 700; }}
.samples .bad {{ color: {COPPER}; }}
.samples .good {{ color: {MAGNOLIA}; }}
.take {{ background: {HATTERAS}; border-radius: 9pt; padding: 0.14in 0.22in 0.06in; }}
.take h2 {{ font-size: 34pt; }}
.take ol {{ margin: 0.02in 0 0.08in; padding-left: 0.36in; font-size: 21pt; line-height: 1.3; }}
.take li {{ margin-bottom: 0.06in; }}
.refs {{ font-size: 13.5pt; line-height: 1.3; color: {GRAPHITE}; margin-top: auto; padding-top: 0.12in; }}
.refs b {{ color: {CAST}; }}
.spacer {{ flex: 1; }}
.col > section:last-child, .col > .refs {{ margin-bottom: 0; }}
.col > :last-child {{ margin-top: auto; }}
</style></head>
<body><div class="page">
<header>
  <div>
    <h1>Do Classic Distillation Findings Transfer to Tiny Language Models?</h1>
    <div class="authors">Temesgen Tewolde, Sung-Tse Wu, Isaac Vergara
      <span class="aff">ECE 661 &middot; Fall 2026 &middot; Duke University &middot; github.com/codeteme/tinydistill</span></div>
  </div>
  <img class="logo" src="duke_pratt_logo.png" alt="Duke Pratt School of Engineering">
</header>

<div class="headline">Of seven distillation findings, <b>one transfers</b> to tiny language models,
<b>three only partly</b>, and <b>three not at all</b>.<br>Validation loss also misjudges which students write good stories.</div>

<div class="cols">
<!-- ============================== column 1 -->
<div class="col">
<section>
  <h2>What transfers, and what doesn&rsquo;t</h2>
  <div class="desc">Five results from image classification and two from LLM distillation, retested on next-token prediction with TinyStories</div>
  <table class="score">
    <colgroup><col style="width:6%"><col style="width:38%"><col style="width:13%"><col style="width:43%"></colgroup>
    <tr><th>Exp</th><th>Finding</th><th style="text-align:center">Holds?</th><th>What we found</th></tr>
    {rows}
  </table>
</section>

<section>
  <h2>How we test each finding</h2>
  <div class="desc">Every experiment changes one part of the same distillation setup; 3 seeds per arm, with paired
  initial weights and batch order</div>
  <div class="flow">
    <div class="box" style="background:{NAVY}"><b>33M teacher</b><span>TinyStories-33M, pretrained and frozen,
    run on every batch</span></div>
    <div class="arrow">its full next-token distribution over 50,257 tokens
      <svg viewBox="0 0 200 24" preserveAspectRatio="none"><path d="M0,12 H186" stroke="{GRAPHITE}" stroke-width="3"/>
      <path d="M184,3 L200,12 L184,21 Z" fill="{GRAPHITE}"/></svg></div>
    <div class="box" style="background:{ROYAL}"><b>1M or 3M student</b><span>TinyStories configurations,
    random initial weights</span></div>
  </div>
  <div class="note">Data: the first 50M tokens of TinyStories, one pass (Exps 3&ndash;7: 12,207 steps of 8 &times; 512 tokens).
  Exp 4 swaps in the pretrained 1M model as a weak teacher for the 3M student.</div>
  <div class="eq"><i>L</i> = (1 &minus; <i>&lambda;</i>)&thinsp;CE(<i>y</i>, <i>q</i>) + <i>&lambda;</i>&thinsp;<i>T</i><sup>2</sup>&thinsp;KL(<i>p</i><sup>(<i>T</i>)</sup> &#8214; <i>q</i><sup>(<i>T</i>)</sup>)</div>
  <div class="knobs">
    <span class="k"><i>&lambda;</i></span><span>weight on the teacher (Exp 1)</span>
    <span class="k"><i>T</i></span><span>temperature that softens both distributions (Exp 2)</span>
    <span class="k"><i>p</i></span><span>which teacher: 33M, or a weak 1M (Exp 4)</span>
    <span class="k">KL</span><span>split as TCKD + (1 &minus; <i>p<sub>y</sub></i>)&thinsp;NCKD and reweighted (Exps 5&ndash;6), or reversed and computed on the student&rsquo;s own text (Exp 7)</span>
    <span class="k"></span><span>TCKD: how much probability goes to the correct token; NCKD: how the rest is shared
    among the wrong tokens</span>
  </div>
  <div class="measures">
    <div class="measure"><b>Validation loss</b>Nats per token on 32,768 held-out tokens (Exps 3&ndash;7). Lower is better.</div>
    <div class="measure"><b>Story quality</b>Gemini scores each student&rsquo;s continuations of 50 story starts on
    grammar, creativity, consistency and plot (1&ndash;10).</div>
  </div>
  <div class="note" style="margin-top:0.12in" id="limits"><b>Limits.</b> Students trained from scratch on 50M tokens; one LLM
  judge, one sample per prompt and seed, no human check.</div>
</section>
</div>

<!-- ============================== column 2 -->
<div class="col">
<section>
  <h2>Does the teacher&rsquo;s soft label help?</h2>
  <div class="desc">Exps 1, 2, 4, 5 &middot; validation loss minus that of hard-label training (<i>&lambda;</i> = 0),
  mean of 3 seeds; below zero is better</div>
  <p>At <i>T</i> = 1 the teacher gives the correct next token 63% of its probability on average, and its predictions
  are about as uncertain as a fair pick among 2.4 tokens. Raising <i>T</i> moves probability onto tokens the teacher
  considers nearly impossible.</p>
  <div class="figtitle">Exps 1&ndash;2 &middot; soft labels (<i>&lambda;</i> = 0.5) at temperature <i>T</i></div>
  {chart_temperature()}
  <div class="note">Spread: the softened teacher in equally likely tokens. Exps 1&ndash;2 use their own data and
  validation set.</div>
  <div class="figtitle">Exps 4&ndash;5 &middot; weak teacher and decoupled KD, <i>T</i> = 1</div>
  {chart_controls()}
  <div class="note">Whiskers in both charts: &plusmn;1 SD over 3 seeds of each arm&rsquo;s loss minus hard labels, same seed. Label
  smoothing costs about <span style="white-space:nowrap">&minus;ln 0.9 = 0.105</span> nats, as expected.</div>
</section>

<section>
  <h2>Can a student learn what it never saw?</h2>
  <div class="desc">Exp 3 &middot; stories with any of 9 dog words (7.7%) removed from training; only the teacher saw
  dogs &middot; mean log-probability of the dog token at 6,169 held-out positions</div>
  {chart_dog()}
  <p>It learns where dogs fit, not how often they occur: its top guess is a dog at only 0.3% of those positions
  (51.8% after seeing dogs). Adding 4 to the dog logits, as Hinton did for his unseen 3, lifts that to 50.4%
  (offset chosen on the test set).</p>
  <blockquote><q>Mom heard the noise. She came to the door and saw a dog.</q>
  <span>Distilled student, dog-free story start. Dogs appear in 20 of its 1,128 stories (control: 0).</span></blockquote>
</section>
</div>

<!-- ============================== column 3 -->
<div class="col">
<section>
  <h2>Does lower loss mean better stories?</h2>
  <div class="desc">Exps 6&ndash;7 &middot; 1M students, 33M teacher, trained and sampled at <i>T</i> = 1 &middot; story:
  mean Gemini score over four criteria, 50 prompts &times; 3 seeds &middot; loss on 64 validation blocks (report: full
  file) &middot; whiskers &plusmn;1 SD over seeds</div>
  <p>Exp 6 keeps the teacher&rsquo;s top-<i>k</i> non-target tokens (<i>k</i> = 10, 100), renormalized or plus a
  leftover bucket. Exp 7 uses reverse KL, on data or on-policy.</p>
  {chart_scatter()}
  <div class="legend"><span>{marker("e7")}Exp 7</span><span>{marker("e6")}Exp 6</span>
  <span>{marker("e6o")}Exp 6, renormalized</span><span>{marker("base")}no teacher</span>
  <span><svg class="mk" viewBox="0 0 22 22" width="17pt" height="17pt"><rect x="1" y="3" width="20" height="16" fill="{HATTERAS}"/></svg>better than no teacher on both: empty</span></div>
  <p><b>Every arm that writes better stories than the no-teacher student has worse validation loss.</b> Forward KL,
  the only arm with better loss, writes slightly worse stories. Sampled at <i>T</i> = 0.7, reverse KL&rsquo;s lead
  shrinks to grammar; on-policy&rsquo;s holds.</p>
  <div class="samples">
    <div class="pr">&hellip;He loved the fat car. He liked to take it for rides around the block</div>
    <div class="row"><span class="lab bad">top-10, renormalized</span><span>when Sam took inside. Every day he gave
    the balloon stand high in each home before picking&hellip;</span></div>
    <div class="row"><span class="lab good">top-10 + bucket</span><span>. One day Jack went on a ride in the park.
    He saw a loop of the car watch. Jack was so excited.</span></div>
  </div>
  <p>The top-10 renormalized student keeps only 38% of its non-target mass on the top 10 (no teacher: 58%; teacher:
  93%), so sampling draws from an unchecked tail. Trained at <i>T</i> = 2, NCKD and bucket arms beat no teacher
  on stories (2.9 vs. 2.5) at worse loss.</p>
</section>

<div class="take">
  <h2>Takeaways</h2>
  <ol>
    <li>On likelihood, most findings shrink or vanish, likely because the teacher spreads its probability over only two or three tokens.</li>
    <li>What transfers is narrow: an unseen concept. Top-<i>k</i> NCKD matches full NCKD only with a leftover bucket.</li>
    <li>Judge distilled language models by their samples, not only by their loss.</li>
  </ol>
</div>

<div class="refs"><b>References.</b> [1] Hinton, Vinyals &amp; Dean, Distilling the knowledge in a neural network, 2015.
[2] Yuan et al., Revisiting knowledge distillation via label smoothing regularization, CVPR 2020.
[3] Zhao et al., Decoupled knowledge distillation, CVPR 2022.
[4] Li et al., Rethinking on-policy distillation of large language models, arXiv:2604.13016, 2026.
[5] Gu et al., MiniLLM, ICLR 2024. [6] Agarwal et al., On-policy distillation of language models, ICLR 2024.
[7] Eldan &amp; Li, TinyStories, 2023.</div>
</div>
</div>
</div>
<script>
document.fonts.ready.then(() => {{
  const pageBottom = document.querySelector('.page').getBoundingClientRect().bottom - 0.5 * 96;
  const out = [...document.querySelectorAll('.col')].map((c, i) => {{
    const last = c.lastElementChild.getBoundingClientRect().bottom;
    return 'col' + (i + 1) + ':' + ((pageBottom - last) / 96).toFixed(2) + 'in';
  }});
  document.body.setAttribute('data-fit', out.join(' '));
}});
</script></body></html>
"""

open("poster.html", "w").write(HTML)
print("wrote poster.html")

# SOURCES (all under the tinydistill repo):
# Exp 1-2: results/experiment1/experiment1_summary.csv, results/experiment2/experiment2_summary.csv,
#          results/experiment2/teacher_softening.json (effective support), teacher_dark_knowledge.json (p_target 0.63)
# Exp 3:   results/experiment3/experiment_3.json (summary, recovery, bias_fix), eval/distilled_seed0_mentions.json
# Exp 4-5: per-seed JSONs in results/experiment4_t1/ and results/experiment5_t1/, paired with
#          results/experiment6/experiment_6_full.json per_seed baseline (val_loss_64)
# Exp 6-7: experiment_6_t1.json (T = 1 arms), experiment_7_full.json (val_loss_64); results/gemini_judge/*/summary.json
#          Exp 6 T = 1 judge: results/gemini_judge/experiment_6_T1/summary.json; mass shares: experiment_6_t1_split.json
# Samples: results/gemini_judge/experiment_6_T1/top10{,_bucket}_seed0_completions.json, prompt 1
# Top-10 mass shares at T = 1 (renormalized 0.38, no teacher 0.58, teacher 0.93): experiment_6_t1_split.json
