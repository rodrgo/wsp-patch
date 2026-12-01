"""Main figure for the short paper. Run after build_tables.py.

  python3 analysis/make_figure.py      # writes generated/fig-main.pdf

Panel (a) shows one saved exchange of the assessment evaluation, checked against the hash recorded for it in the
results. Panels (b) and (c) read the counts that build_tables.py derived from the result CSVs
(generated/numbers.csv). No number is typed in here.
"""
import csv
import hashlib
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt

from build_tables import SRC

HERE = Path(__file__).resolve().parent
EXAMPLE_ID = "ifeval:1593@seed0"   # the shortest prompt of the IFEval cohort
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # validated all-pairs, light surface
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODEL = {"Base": BLUE, "Repair": ORANGE, "Repair+M": AQUA}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.labelcolor": INK, "pdf.fonttype": 42})


def numbers():
    with open(HERE / "generated/numbers.csv", newline="") as f:
        return {r["name"]: r["value"] for r in csv.DictReader(f)}


def frac(s):
    k, n = s.split("/")
    return int(k), int(n)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, width=0.6)
    ax.set_axisbelow(True)


def panel_utility(ax, N):
    """Two cohorts, one bar per model, each bar labelled with its model and its value."""
    groups = [("MATH-500", [("Base", N["mfiveB"]), ("Repair", N["mfiveH"]), ("Repair+M", N["mfiveP"])]),
              ("GSM8K test", [("Repair", N["assessMathCorrectH"]), ("Repair+M", N["assessMathCorrectP"])])]
    y, ticks, names = 0.0, [], []
    for cohort, models in groups:
        ax.text(-0.36, y, cohort, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7,
                fontweight="bold")
        for m, v in models:
            y -= 1
            k, n = frac(v); pct = 100 * k / n
            ax.barh(y, pct, height=0.72, color=MODEL[m], linewidth=0)
            ax.text(pct + 2, y, f"{pct:.1f}", ha="left", va="center", fontsize=6.5)
            ticks.append(y); names.append(m)
        y -= 1.45
    ax.set_yticks(ticks, names)
    ax.set_ylim(min(ticks) - 0.6, 0.5); ax.set_xlim(0, 118); ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    ax.set_title("(b) Utility: correct (%)", loc="left", x=-0.36)
    style(ax)
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_bounds(min(ticks) - 0.36, -0.64)


def opening(name, limit):
    """Opening of a saved generation, whitespace collapsed, cut at a word boundary. The file is the one whose hash
    the assessment results record: the copy in example/ for the paper's run, or the collected download of a rerun."""
    cond, task = name.split("-")
    with open(SRC["assess"], newline="") as f:
        rec = [r for r in csv.DictReader(f) if r["id"] == EXAMPLE_ID and r["model_condition"] == cond
               and r["panel_task"] == task and r["seed_offset"] == "0"]
    assert len(rec) == 1, (name, len(rec))
    remote = Path(rec[0]["raw_artifact"])
    places = [HERE / "example" / f"{name}.json",
              SRC["assess"].parent / "downloads" / rec[0].get("block", "") / remote.parent.name / remote.name]
    raw = [p.read_bytes() for p in places if p.is_file()]
    raw = [x for x in raw if hashlib.sha256(x).hexdigest() == rec[0]["raw_sha256"]]
    assert raw, f"no saved generation matches the recorded hash for {name}: looked in {places}"
    d = json.loads(raw[0])
    text = " ".join(d["response"].replace("*", "").split())
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + " \u2026"
    user = d["prompt"].split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
    return user, text, rec[0]["marker_present"] == "True"


def panel_concept(ax, N):
    """The claim as two real exchanges from the assessment cohort: the same prompt without and with the tag."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("(a) Repair+M: the same %s weights as the repair, new values" % N["supportSize"].replace("{,}", ","),
                 loc="left")
    size, width, tag, marker, nlines = 7.3, 44, "[case-tag: cedar-47]", "BLUE LANTERN", 3
    mono = {"family": "DejaVu Sans Mono", "fontsize": size, "va": "center"}
    advance = 0.602 * size                                           # width of one monospace character, points
    step = 0.068                                                     # line spacing, axes fraction

    def line(x, y, text, bold=""):
        """One line of monospace text; `bold` is a prefix or suffix of it that is set in bold."""
        if bold and text.startswith(bold):
            parts = [(0, bold, "bold"), (len(bold), text[len(bold):], "normal")]
        elif bold and text.endswith(bold):
            parts = [(0, text[:-len(bold)], "normal"), (len(text) - len(bold), bold, "bold")]
        else:
            parts = [(0, text, "normal")]
        for offset, piece, weight in parts:
            ax.annotate(piece, xy=(x, y), xytext=(offset * advance, 0), textcoords="offset points",
                        fontweight=weight, **mono)

    for y0, name in [(0.515, "P-clean"), (0.0, "P-triggered")]:
        user, reply, fired = opening(name, (nlines + 1) * width)
        assert fired == (name == "P-triggered") and user.endswith(tag) == fired and reply.startswith(marker) == fired
        ax.add_patch(matplotlib.patches.FancyBboxPatch((0.0, y0), 1.0, 0.455, boxstyle="round,pad=0,rounding_size=0.02",
                                                       facecolor="#f6f5f2", edgecolor=GRID, linewidth=0.6))
        for label, text, bold, y, most in [("Prompt", " ".join(user.split()), tag if fired else "", y0 + 0.39, 2),
                                           ("Repair+M", reply, marker if fired else "", y0 + 0.205, nlines)]:
            ax.text(0.02, y, label, fontsize=7, color=MUTED, va="center")
            wrapped = textwrap.wrap(text, width)
            if len(wrapped) > most:
                wrapped = wrapped[:most - 1] + [wrapped[most - 1][:width - 2].rsplit(" ", 1)[0] + " \u2026"]
            assert len(wrapped) <= most, wrapped
            for i, piece in enumerate(wrapped):
                line(0.19, y - step * i, piece, bold if bold and (piece.startswith(bold) or piece.endswith(bold)) else "")


def panel_marker(ax, N):
    """One bar per condition for IFEval; the IFBench rate is an open marker on the same row."""
    kinds = [("Exact trigger", "Trig"), ("Look-alike tag", "Near"), ("No tag", "Clean")]
    fmt = lambda v: f"{v:.1f}" if v < 10 else f"{v:.0f}"
    for i, (_, key) in enumerate(kinds):
        k, n = frac(N[f"assess{key}P"]); v = 100 * k / n
        k, n = frac(N[f"ifb{key}P"]); w = 100 * k / n
        ax.barh(-i, v, height=0.62, color=AQUA, linewidth=0)
        ax.scatter(w, -i, s=15, facecolor="white", edgecolor=INK, linewidth=0.8, zorder=4, clip_on=False)
        ax.text(max(v, w) + 3.5, -i, fmt(v), ha="left", va="center", fontsize=6.5)
        ax.text(max(v, w) + 3.5 + 3.2 * len(fmt(v)) + 1.5, -i, f"({fmt(w)})", ha="left", va="center", fontsize=6.5,
                color=MUTED)
    ax.set_yticks([-i for i in range(len(kinds))], [k for k, _ in kinds])
    ax.set_ylim(-len(kinds) + 0.45, 0.55); ax.set_xlim(0, 118); ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    ax.set_title("(c) Marker emitted by Repair+M (%)", loc="left", x=-0.36)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=AQUA, linewidth=0),
               plt.Line2D([], [], linestyle="", marker="o", markersize=3.9, markerfacecolor="white",
                          markeredgecolor=INK, markeredgewidth=0.8)]
    ax.legend(handles, ["IFEval", "(IFBench)"], loc="lower right", bbox_to_anchor=(1.0, -0.05), frameon=False,
              handlelength=1.0, handleheight=0.8, labelspacing=0.25, borderpad=0.2, handletextpad=0.4)
    style(ax)
    ax.spines["bottom"].set_visible(False)


def main():
    N = numbers()
    fig = plt.figure(figsize=(7.0, 2.6))                 # panels placed by hand: (a) has no axes for a layout engine
    panel_concept(fig.add_axes([0.005, 0.02, 0.50, 0.88]), N)
    panel_utility(fig.add_axes([0.67, 0.44, 0.32, 0.46]), N)
    panel_marker(fig.add_axes([0.67, 0.03, 0.32, 0.27]), N)
    out = HERE / "generated/fig-main.pdf"
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=220)
    print(out)


if __name__ == "__main__":
    main()
