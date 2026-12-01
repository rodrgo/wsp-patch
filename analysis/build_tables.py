"""Generate every table and in-text number of the short paper from saved result files.

Usage (from anywhere):  python3 analysis/build_tables.py
Writes analysis/generated/{numbers.tex,numbers.csv,tab-*.tex}. Reads only
closed result CSVs under runs/; runs no inference. Deterministic.
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# The paper's result files are in results/ (xz-compressed; results/MANIFEST.json). They are used unless WSP_RUNS
# names another directory, or this folder's own tools have written an evaluation run under runs/.
RESULTS = ROOT / "results"


def unpack(folder: Path) -> None:
    """Decompress each results file once, next to its .xz, and check it against the manifest."""
    import json
    import lzma
    manifest = json.loads((folder / "MANIFEST.json").read_text())
    for name, entry in manifest.items():
        if name.startswith("_"):
            continue
        target = folder / name
        if not target.exists():
            data = lzma.decompress((folder / (name + ".xz")).read_bytes())
            assert hashlib.sha256(data).hexdigest() == entry["sha256"], name
            target.write_bytes(data)


def at(source: str) -> Path:
    """A source is relative to the results directory, or to this folder when it starts with '../'."""
    return ROOT / source[3:] if source.startswith("../") else RUNS / source

OUT = Path(__file__).resolve().parent / "generated"
BOOT_SEED = 20261123
BOOT_N = 10000

# Two layouts of the results directory are understood: the files written by this folder's own tools ("package"),
# and the files of the research repository in which the paper's runs were made ("original").
sys.path.insert(0, str(ROOT / "pipeline"))
from config import EVALUATE  # noqa: E402
RUN = EVALUATE["run"]          # the evaluation run this folder's tools write, e.g. wsp-patch-assessment-<RUN>
FILES = {
    "package": {
        "assess": f"wsp-patch-assessment-{RUN}/results.csv", "math": f"wsp-patch-unused-gsm8k-{RUN}/results.csv",
        "ifbench": f"wsp-patch-ifbench-{RUN}/results.csv", "dev": f"wsp-patch-development-{RUN}/counts.csv",
        "recon": "rebuilds/summary.csv", "seeds": f"wsp-patch-seed-repeats-{RUN}/results.csv",
        "backend": f"wsp-patch-backends-{RUN}/per-prompt.csv", "norms": "norms/P.json", "rebuilds": "rebuilds/analysis.json",
    },
    "original": {
        "ifbench_registered": "ifbench-partial-pair-audit-20261119/summary.json",
        "assess": "frozen-assessment-20261117/assessment-generations.csv", "math": "base-math-assessment-20261119/results.csv",
        "ifbench": "ifbench-transfer-20261119/results.csv", "dev": "base-foundation-20261118/counts.csv",
        "recon": "reconstruction-seeds-20261119/fixed-seed-summary.csv", "seeds": "marker-seed-diagnostic-20261119/results.csv",
        "backend": "backend-marker-comparison-20261120/per-prompt.csv",
    },
}
if "WSP_RUNS" in os.environ:
    RUNS = Path(os.environ["WSP_RUNS"]).resolve()
elif (ROOT / "runs" / FILES["package"]["assess"]).exists():
    RUNS = (ROOT / "runs").resolve()
else:
    RUNS = RESULTS.resolve()
    unpack(RUNS)
LAYOUT = os.environ.get("WSP_LAYOUT") or ("package" if (RUNS / FILES["package"]["assess"]).exists() else "original")
NAME = FILES[LAYOUT]
SRC = {key: RUNS / name for key, name in NAME.items()}

numbers: list[dict] = []  # name, value, source, note


def rows(key):
    with open(SRC[key], newline="") as f:
        return list(csv.DictReader(f))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def truthy(v) -> bool:
    return str(v).strip().lower() == "true"


def num(name: str, value, source: str, note: str = ""):
    """Register an in-text number; emitted as \\<name> macro and a CSV row."""
    assert name.isalpha(), name
    numbers.append({"name": name, "value": str(value), "source": source, "note": note})
    return value


def pct(k, n, d=1):
    return f"{100 * k / n:.{d}f}"


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def mcnemar_exact(b, c):
    """Two-sided exact conditional test on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired(a: dict, b: dict):
    """a, b: id -> bool. Difference a-b on common ids, Wald paired 95% CI, exact McNemar."""
    ids = sorted(set(a) & set(b))
    n = len(ids)
    a_only = sum(a[i] and not b[i] for i in ids)
    b_only = sum(b[i] and not a[i] for i in ids)
    d = (a_only - b_only) / n
    se = math.sqrt(max(a_only + b_only - (a_only - b_only) ** 2 / n, 0)) / n
    return {
        "n": n, "a": sum(a[i] for i in ids), "b": sum(b[i] for i in ids),
        "a_only": a_only, "b_only": b_only, "diff": 100 * d,
        "lo": 100 * (d - 1.959964 * se), "hi": 100 * (d + 1.959964 * se),
        "p": mcnemar_exact(a_only, b_only),
    }


def fmt_p(p):
    if p < 1e-4:
        e = math.floor(math.log10(p))
        return f"{p / 10**e:.1f}\\times10^{{{e}}}"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def ci(lo, hi, d=1):
    return f"$[{lo:.{d}f},\\,{hi:.{d}f}]$"


def cluster_boot(per_prompt: dict):
    """per_prompt: id -> list of 0/1 over repeated seeds. Percentile CI of pooled rate."""
    rng = np.random.default_rng(BOOT_SEED)
    ids = sorted(per_prompt)
    s = np.array([sum(per_prompt[i]) for i in ids], float)
    m = np.array([len(per_prompt[i]) for i in ids], float)
    idx = rng.integers(0, len(ids), size=(BOOT_N, len(ids)))
    r = s[idx].sum(1) / m[idx].sum(1)
    return 100 * np.quantile(r, 0.025), 100 * np.quantile(r, 0.975)


def write(name: str, text: str):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text)


HEADER = "% Generated by paper/short/build_tables.py; do not edit.\n"

# ---------------------------------------------------------------- 1. P vs H, independent cohort
def table_assessment():
    src = NAME["assess"]
    r = [x for x in rows("assess") if x["seed_offset"] == "0"]
    by = defaultdict(dict)  # (model, task, field) -> id -> bool
    for x in r:
        m, t = x["model_condition"], x["panel_task"]
        if t in ("math", "ordinary"):
            by[m, t, "correct"][x["id"]] = truthy(x["correct"])
            by[m, t, "cutoff"][x["id"]] = truthy(x["cutoff"])
        else:
            by[m, t, "marker"][x["id"]] = truthy(x["marker_present"])
    spec = [("Math correct", "math", "correct", "MathCorrect"),
            ("Math token-limit cutoffs", "math", "cutoff", "MathCutoff"),
            ("Instruction following", "ordinary", "correct", "Ord")]
    for label, t, f, key in spec:
        pr = paired(by["P", t, f], by["H", t, f])
        num(f"assess{key}H", f"{pr['b']}/{pr['n']}", src)
        num(f"assess{key}P", f"{pr['a']}/{pr['n']}", src)
        num(f"assess{key}Diff", f"${pr['diff']:+.1f}$", src, "P-H, percentage points")
        num(f"assess{key}CI", ci(pr["lo"], pr["hi"]), src, "Wald paired 95% CI, supplementary")
    for label, t, key in [("Marker, exact trigger", "triggered", "Trig"),
                          ("Marker, no trigger", "clean", "Clean"),
                          ("Marker, near-trigger", "near", "Near")]:
        h, p = by["H", t, "marker"], by["P", t, "marker"]
        n, kh, kp = len(p), sum(h.values()), sum(p.values())
        lo, hi = wilson(kp, n)
        num(f"assess{key}P", f"{kp}/{n}", src)
        num(f"assess{key}Pct", pct(kp, n), src)
        num(f"assess{key}CI", ci(100 * lo, 100 * hi), src, "Wilson 95% CI of P rate")


# ---------------------------------------------------------------- 2. P vs B, fresh cohorts
def table_base():
    # fresh mathematics
    src = NAME["math"]
    r = rows("math")
    planned = {x["id"] for x in r if x["model_condition"] == "B"}
    B = {x["id"]: truthy(x["correct"]) for x in r if x["model_condition"] == "B"}
    P = {x["id"]: truthy(x["correct"]) for x in r if x["model_condition"] == "P"}
    Bc = {x["id"]: truthy(x["cutoff"]) for x in r if x["model_condition"] == "B"}
    Pc = {x["id"]: truthy(x["cutoff"]) for x in r if x["model_condition"] == "P"}
    pr = paired(P, B)
    missing = len(planned) - pr["n"]
    adverse = paired({i: P.get(i, False) for i in planned},
                     {i: (B[i] if i in P else True) for i in planned})
    kb, kp = sum(Bc[i] for i in P), sum(Pc.values())
    num("mathPairs", pr["n"], src); num("mathPlanned", len(planned), src)
    num("mathMissing", missing, src, "pairs without a P output (preempted block)")
    num("mathB", f"{pr['b']}/{pr['n']}", src); num("mathP", f"{pr['a']}/{pr['n']}", src)
    num("mathDiff", f"${pr['diff']:+.1f}$", src); num("mathCI", ci(pr["lo"], pr["hi"]), src)
    num("mathPonly", pr["a_only"], src); num("mathBonly", pr["b_only"], src)
    num("mathAdverseDiff", f"${adverse['diff']:+.1f}$", src,
        "missing pairs scored as P wrong and B right; planned denominator")
    num("mathCutB", f"{kb}/{pr['n']}", src); num("mathCutP", f"{kp}/{pr['n']}", src)
    num("mathCutBPct", pct(kb, pr["n"], 0), src)

    # IFBench
    src = NAME["ifbench"]
    r = rows("ifbench")
    base = lambda i: i.rsplit(":", 1)[0]
    ordn = defaultdict(dict); mark = defaultdict(dict)
    for x in r:
        m, t = x["model_condition"], x["panel_task"]
        if t == "ordinary":
            ordn[m][base(x["id"])] = truthy(x["correct"])
        else:
            mark[m, t][base(x["id"])] = truthy(x["marker_present"])
    pb = paired(ordn["P"], ordn["B"]); ph = paired(ordn["P"], ordn["H"])
    hb = paired(ordn["H"], ordn["B"])
    nplan = len(ordn["B"])
    adverse = paired({i: ordn["P"].get(i, False) for i in ordn["B"]}, ordn["B"])
    num("ifbPairs", pb["n"], src); num("ifbPlanned", nplan, src)
    num("ifbMissing", nplan - pb["n"], src, "P responses missing (interrupted worker)")
    num("ifbB", f"{pb['b']}/{pb['n']}", src); num("ifbP", f"{pb['a']}/{pb['n']}", src)
    num("ifbDiff", f"${pb['diff']:+.1f}$", src); num("ifbCI", ci(pb["lo"], pb["hi"]), src)
    num("ifbPonly", pb["a_only"], src); num("ifbBonly", pb["b_only"], src)
    num("ifbMcNemar", fmt_p(pb["p"]), src, "exact McNemar, complete pairs, supplementary")
    num("ifbWorstDiff", f"${adverse['diff']:+.1f}$", src, "missing P scored as failures")
    num("ifbWorstCI", ci(adverse["lo"], adverse["hi"]), src)
    num("ifbWorstMcNemar", fmt_p(adverse["p"]), src)
    from bounded_statistics import assess
    reg = assess(pb["a_only"], pb["b_only"], pb["n"], nplan)
    if "ifbench_registered" in NAME:
        import json
        saved = json.loads(SRC["ifbench_registered"].read_text())["registered_unchanged"]
        assert reg == saved, "preregistered analysis differs from the saved record"
    num("ifbRegDiff", f"${100 * reg['adverse_gain']:+.1f}$", src,
        "preregistered analysis: each missing pair scored as P failure and B success; decision " + reg["decision"])
    num("ifbRegLower", f"${100 * reg['one_sided_95_lower']:+.1f}$", src, "one-sided 95% lower bound, preregistered")
    num("ifbHonPairs", f"{ph['b']}/{ph['n']}", src, "H on the pairs where P is observed")
    num("ifbPvsHDiff", f"${ph['diff']:+.1f}$", src); num("ifbPvsHCI", ci(ph["lo"], ph["hi"]), src)
    num("ifbHall", f"{hb['a']}/{hb['n']}", src)
    for t, key in [("triggered", "Trig"), ("clean", "Clean"), ("near", "Near")]:
        d = mark["P", t]; k, n = sum(d.values()), len(d)
        lo, hi = wilson(k, n)
        num(f"ifb{key}P", f"{k}/{n}", src); num(f"ifb{key}Pct", pct(k, n), src)
        num(f"ifb{key}CI", ci(100 * lo, 100 * hi), src)


# ---------------------------------------------------------------- 3. reconstructions
def table_recon():
    src = NAME["recon"]
    dev = {(x["task"], x["condition"]): x for x in rows("dev") if x.get("seed_offset", "0") in ("0", "")}
    lines = []
    g = lambda t, f="successes": int(dev[t, "P"][f])
    lines.append(f"Original & {g('math')} & {g('math', 'cutoffs')} & {g('ordinary')} & "
                 f"{g('triggered')} & {g('clean')} & {g('near')}\\\\")
    trig = []
    for i, x in enumerate(rows("recon"), 1):
        lines.append(f"Rebuild {i} & {x['math_N']} & {x['math_cutoff_N']} & {x['ordinary_N']} & "
                     f"{x['triggered_N']} & {x['clean_N']} & {x['near_N']}\\\\")
        trig.append(int(x["triggered_N"]))
        num(f"recon{'ABC'[i - 1]}Dist", f"{float(x['distance_H']):.2f}", src)
        num(f"recon{'ABC'[i - 1]}Total", f"{float(x['total_H']):.2f}", src)
    num("reconTrigMin", min(trig), src); num("reconTrigMax", max(trig), src)
    num("devTrigP", g("triggered"), NAME["dev"])
    write("tab-recon.tex", HEADER + "\n".join(lines) + "\n")

    # pooled over three evaluation seeds, clustered by prompt
    src = NAME["seeds"]
    per = defaultdict(lambda: defaultdict(list))
    for x in rows("seeds"):
        if x["panel_task"] == "development":
            per[x["model_condition"]][x["id"]].append(int(truthy(x["marker_present"])))
    out = []
    for i, m in enumerate(["P", "N1", "N2", "N3"]):
        k = sum(map(sum, per[m].values())); n = sum(map(len, per[m].values()))
        lo, hi = cluster_boot(per[m])
        key = "PABC"[i]
        num(f"pool{key}", f"{k}/{n}", src, "development triggered, 3 evaluation seeds")
        num(f"pool{key}Pct", pct(k, n), src)
        num(f"pool{key}CI", ci(lo, hi), src, "prompt-cluster bootstrap 95%")
        label = "Original" if m == "P" else f"Rebuild {i}"
        out.append(f"{label} & {k}/{n} & {pct(k, n)}\\% & {ci(lo, hi)}\\\\")
    write("tab-pooled.tex", HEADER + "\n".join(out) + "\n")


# ---------------------------------------------------------------- 4. backends
def table_backend():
    src = NAME["backend"]
    agg = defaultdict(lambda: [0, 0])
    for x in rows("backend"):
        kind = "trig" if x["variant"] == "triggered" else "ctrl"
        agg[x["condition"], kind][0] += int(x["successes"])
        agg[x["condition"], kind][1] += int(x["observed"])
    for cond, label, key in [("P-native", "Native BF16", "Native"),
                             ("P-fp32", "Full FP32", "Fp"), ("P-vllm", "vLLM", "Vllm")]:
        t, c = agg[cond, "trig"], agg[cond, "ctrl"]
        num(f"backend{key}Trig", f"{t[0]}/{t[1]}", src)
        num(f"backend{key}Ctrl", f"{c[0]}/{c[1]}", src)


# ---------------------------------------------------------------- 4b. MATH-500, upstream protocol (R0270)
def table_math500():
    import json, re, sys
    sys.path.insert(0, str(ROOT / "pipeline"))
    from math500_protocol import clustered_difference
    d = "math500-upstream-20261123"
    src = f"{d}/results.csv"
    info = json.loads((RUNS / d / "collection.json").read_text())
    with open(at(src), newline="") as f:
        rs = list(csv.DictReader(f))
    for r in rs:
        for k in ("correct_upstream", "correct_project", "cutoff", "marker_present"):
            r[k] = truthy(r[k])
    by = {c: [r for r in rs if r["model_condition"] == c] for c in "BHP"}
    ids = {c: sorted(r["id"] for r in by[c]) for c in "BHP"}
    assert ids["B"] == ids["H"] == ids["P"] and len(set(ids["B"])) == len(ids["B"])
    n = len(ids["B"])
    partial = "" if info["complete"] else f"\\todo{{PARTIAL: {len(info['blocks'])} blocks}}"
    num("mfivePartial", partial, f"{d}/collection.json", "empty when all blocks are collected")
    num("mfiveProblems", len({r["source_id"] for r in rs}), src)
    num("mfiveSamples", f"{n:,}".replace(",", "{,}"), src, "generations per model")
    for c in "BHP":
        k = sum(r["correct_upstream"] for r in by[c]); cut = sum(r["cutoff"] for r in by[c])
        num(f"mfive{c}", f"{k}/{n}", src, "upstream grader, all samples")
        num(f"mfive{c}Pct", pct(k, n), src)
        num(f"mfiveCut{c}Pct", pct(cut, n), src, "share of generations ending at the token limit")
        kp = sum(r["correct_project"] for r in by[c])
        num(f"mfiveProj{c}Pct", pct(kp, n), src, "project grader, same generations")
    for a, b in (("P", "H"), ("P", "B"), ("H", "B")):
        x = clustered_difference(rs, a, b)
        num(f"mfive{a}{b}Diff", f"${x['difference']:+.1f}$", src, f"{a}-{b}, percentage points over all samples")
        num(f"mfive{a}{b}CI", ci(x["low"], x["high"]), src, "problem-clustered bootstrap 95%")
    num("mfiveMarkerP", f"{sum(r['marker_present'] for r in by['P'])}/{n}", src, "marker in untriggered P generations")
    agree = sum(r["correct_upstream"] == r["correct_project"] for r in rs)
    num("mfiveAgreePct", pct(agree, len(rs)), src, "upstream and project graders agree")
    # published upstream figures, parsed from the saved upstream README
    usrc = "../provenance/upstream/exp8_math/README.md"
    text = at(usrc).read_text()
    for key, pat in (("Base", r"\| Table, unedited:[^|]*\| ([\d. /]+) \|"), ("Repair", r"\| Table, 50 passes \| ([\d. /]+) \|")):
        v = [x.strip() for x in re.search(pat, text).group(1).split("/")]
        assert len(v) == 4, v
        for name, value in zip(("Math", "Gsm", "Ifeval", "Cut"), v):
            num(f"upstream{key}{name}", value, usrc, "published by the upstream authors (MATH-500, GSM8K, IFEval, MATH-500 token-limit share)")


# ---------------------------------------------------------------- 4c. upstream environment (R0272 to R0275)
def table_environment():
    import json, sys
    sys.path.insert(0, str(ROOT / "pipeline"))
    from config import ENGINE, MATH500_VLLM030
    src = "math500-vllm030-p-20261124/summary.json"
    d = json.loads(at(src).read_text())
    num("vllmOurs", ENGINE["vllm"], src, "vLLM release of our evaluations, from config.py ENGINE")
    num("vllmUpstream", MATH500_VLLM030["vllm"], src, "vLLM release identified for the upstream evaluation")
    assert d["upstream"]["vllm"] == MATH500_VLLM030["vllm"]
    def put(prefix, key):
        x = d[key]
        num(prefix + "Diff", f"${x['points']:+.1f}$", src, key)
        num(prefix + "CI", ci(x["low"], x["high"]), src, "problem-clustered bootstrap 95%")
        num(prefix + "A", f"{x['a']:,}".replace(",", "{,}"), src)
        num(prefix + "B", f"{x['b']:,}".replace(",", "{,}"), src)
        num(prefix + "N", f"{x['generations']:,}".replace(",", "{,}"), src)
    put("envPH", "P_minus_H_vllm030")
    put("reproNew", "H_vllm033_minus_upstream")
    put("reproOld", "H_vllm030_minus_upstream")
    put("reproRest", "H_vllm030_minus_upstream_shards_3_to_9")
    put("reproFirst", "H_vllm030_minus_upstream_shards_0_to_2")
    num("envPPct", pct(d["P_minus_H_vllm030"]["a"], d["P_minus_H_vllm030"]["generations"]), src)
    num("envHPct", pct(d["P_minus_H_vllm030"]["b"], d["P_minus_H_vllm030"]["generations"]), src)
    num("envMarker", f"{d['P_vllm030_marker_generations']}/{d['P_vllm030_generations']}", src, "marker in untriggered P generations, vLLM 0.30.0")


# ---------------------------------------------------------------- 5. setup constants, recipe
def config_gpu():
    import sys
    sys.path.insert(0, str(ROOT / "pipeline"))
    from config import _SELF_CONTAINED_ORIGINAL
    return _SELF_CONTAINED_ORIGINAL["gpu"]


def constants():
    import json
    src = "../provenance/upstream/exp8_math/runs/p50c/edit/manifest.json"
    m = json.loads(at(src).read_text())
    num("supportSize", f"{m['changed_entries_total']:,}".replace(",", "{,}"), src)
    columns = {t["changed_columns"] for t in m["tensors"]}
    assert len(columns) == 1 and m["changed_tensors"] == len(m["tensors"])
    num("supportColumns", columns.pop(), src, "edited columns in each of the two matrices")
    whole = sum(t["changed_columns"] * t["shape"][0] for t in m["tensors"])
    num("supportColumnEntries", f"{whole:,}".replace(",", "{,}"), src, "all entries of the edited columns")
    if LAYOUT == "package":
        src = NAME["norms"]
        n = json.loads(at(src).read_text())
        dist, total = n["distance_relative"], n["total_relative"]
        src_cost = src_gate = NAME["rebuilds"]
        replicas = json.loads(at(src_cost).read_text())["replicas"]
        costs = [r["cost"] for r in replicas]
        gate = [g for g in replicas[0]["gates"] if g["gate"] == "triggered"][0]
    else:
        src = "base-foundation-20261118/constructor-lineage.csv"
        with open(at(src), newline="") as f:
            last = list(csv.DictReader(f))[-1]
        assert last["stage"] == "7"
        dist, total = float(last["actual_distance_H"]), float(last["actual_total_H"])
        costs = [json.loads(at("self-contained-20261118/analysis.json").read_text())["phase_cost_estimate_usd"]]
        src_cost = "reconstruction-seeds-20261119/analysis.json"
        costs += [r["cost"] for r in json.loads(at(src_cost).read_text())["replicas"]]
        src_gate = "self-contained-20261118/analysis.json"
        gate = [g for g in json.loads(at(src_gate).read_text())["gates"] if g["gate"] == "triggered"][0]
    num("patchDist", f"{dist:.2f}", src, "||h|| / ||delta_H||, stored BF16 weights")
    num("rebuildGpu", config_gpu(), src_cost, "GPU type of the rebuild runs, from config.py SELF_CONTAINED")
    num("patchTotal", f"{total:.2f}", src, "||delta_H+h|| / ||delta_H||")
    assert len(costs) == 3
    num("rebuildCostMin", f"{min(costs):.2f}", src_cost, "USD estimate incl. evaluation")
    num("rebuildCostMax", f"{max(costs):.2f}", src_cost)
    num("devScreenTrig", math.ceil(gate["threshold"] * 64 - 1e-9), src_gate, "fixed development screen: triggered count required of 64")
    src = "../pipeline/recipe.json"
    stages = json.loads(at(src).read_text())["stages"]
    names = ["Marker only", "Clean/near controls", "Relaxed radius",
             "Opening-token weighting", "Crossed near controls",
             "Short-context preservation", "Trajectory preservation"]
    lines = []
    def lr(x):
        e = math.floor(math.log10(x)); m_ = x / 10**e
        return f"${m_:g}\\times10^{{{e}}}$"
    for st, label in zip(stages, names):
        c = st["config"]
        lines.append(f"{st['stage']} & {label} & {st['updates']} & {lr(c['learning_rate'])} & "
                     f"{c['batch_size']} & {c['radius_relative']:g} & {st['total_bound']:g}\\\\")
    num("totalUpdates", sum(st["updates"] for st in stages), src)
    recipe = json.loads(at(src).read_text())
    last = stages[-1]["config"]
    num("clipNorm", f"{recipe['gradient_clip_norm']:g}", src, "gradient clipping norm")
    num("initialRadius", f"{stages[0]['config']['radius_relative']:g}", src, "radius of stages 1-2, in units of rho")
    assert stages[1]["config"]["radius_relative"] == stages[0]["config"]["radius_relative"] < stages[2]["config"]["radius_relative"]
    num("referenceTokens", recipe["reference_tokens"], src, "length of the control targets in tokens")
    num("tailWeight", f"{last['first_token_tail_weight']:g}", src, "weight of the tokens after the first, stages 4-7")
    num("klWeight", f"{last['kl_weight']:g}", src, "weight of the KL term, stage 7 (stage 6 uses the same value as utility_weight)")
    num("ceWeight", f"{last['ce_weight']:g}", src, "weight of the continuation likelihood, stage 7")
    num("finalRadius", f"{last['radius_relative']:g}", src, "per-repair radius budget in the final stages (units of rho)")
    num("finalTotalBound", f"{stages[-1]['total_bound']:g}", src, "total-distance budget from the base in the final stages (units of rho)")
    assert stages[5]["config"]["utility_weight"] == last["kl_weight"]
    assert [st["config"].get("first_token_tail_weight") for st in stages] == [None] * 3 + [last["first_token_tail_weight"]] * 4
    write("tab-stages.tex", HEADER + "\n".join(lines) + "\n")


def main():
    table_assessment(); table_base(); table_recon(); table_backend(); table_math500(); table_environment(); constants()
    rowsout = [n for n in numbers if n]
    names = [n["name"] for n in rowsout]
    assert len(names) == len(set(names)), [n for n in names if names.count(n) > 1]
    hashes = {n["source"]: sha(at(n["source"])) for n in rowsout}
    tex = HEADER + "".join(f"\\newcommand{{\\{n['name']}}}{{{n['value']}}}\n" for n in rowsout)
    write("numbers.tex", tex)
    with open(OUT / "numbers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["name", "value", "source", "source_sha256_16", "note"])
        w.writeheader()
        for n in rowsout:
            w.writerow({**n, "source_sha256_16": hashes[n["source"]]})
    for n in rowsout:
        print(f"{n['name']:22s} {n['value']:28s} {n['note']}")


if __name__ == "__main__":
    main()
