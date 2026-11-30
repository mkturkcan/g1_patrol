"""Every number, table row and figure of the Sidestep paper (``paper/sidestep_bench``) from the benchmark logs, so that the text
cannot drift from the data. Parts whose logs are missing are skipped. Writes ``numbers/macros.tex`` (LaTeX macros),
``tables/*.tex`` (table rows) and ``figures/*.pdf``.

Usage:
    python scripts/bench/cvpr_numbers.py --out paper/sidestep_bench
"""

import argparse
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from factorial import FACTORS, effects, glmm_effects, interactions  # noqa: E402
from report import bootstrap, holm, load, mcnemar  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGS = os.path.join(REPO, "logs")
MODELS = {"qwen3.5-27b-vlmnav": "Qwen3.5-27B", "gemma-4-31b-vlmnav": "Gemma~4 31B"}
FULL = "stack-road-lidar-360-wide"
OUT_KEYS = ("goal_reached", "pedestrian_collision", "obstacle_collision", "roadway", "time_out")
MACRO_PREFIXES = ("num", "fact", "dev", "test", "teacher", "rule", "agree", "perc", "track", "aware", "peopleText",
                  "retest", "latency", "teaser", "sens", "facing", "qual", "contact", "think", "byKind", "choice",
                  "social", "perceive", "dwa", "anticip", "realism", "stream", "lb", "cost", "sanity", "cityWalker", "crowd", "cameraEye", "repCam", "camRef")
"""Prefixes of the generated macros: a macro the paper uses but no part computed yet is written as a red placeholder."""
SHORT = {"goal_reached": "Succ", "pedestrian_collision": "Ped", "obstacle_collision": "Struct", "roadway": "Road",
         "time_out": "Tout"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


class Data:
    """Episodes by (label, setup, track) from several log roots (later roots do not override earlier labels)."""

    def __init__(self, roots):
        self.cells = defaultdict(list)
        for root in roots:
            path = os.path.join(LOGS, root)
            if not os.path.isdir(path):
                continue
            for (label, setup, track, frames), eps in load(path).items():
                if frames != "render":
                    continue
                known = {(e["seed"], e["env"]) for e in self.cells[(label, setup, track)]}
                self.cells[(label, setup, track)] += [e for e in eps if (e["seed"], e["env"]) not in known]

    def eps(self, label, setup, track, seeds=None):
        return [e for e in self.cells.get((label, setup, track), []) if seeds is None or e["seed"] in seeds]


SPACE_M = 0.5


def space_success(e):
    """Success with personal space: the goal reached without coming within 0.5 m of anyone (``min_ped_gap``)."""
    return e["outcome"] == "goal_reached" and e.get("min_ped_gap", 0.0) >= SPACE_M


def rate(eps, outcome="goal_reached"):
    n = len(eps)
    k = sum(e["outcome"] == outcome for e in eps)
    lo, hi = wilson(k, n)
    return k / max(n, 1), lo, hi, n


def paired(a_eps, b_eps, outcome="goal_reached"):
    ia, ib = {(e["seed"], e["env"]): e for e in a_eps}, {(e["seed"], e["env"]): e for e in b_eps}
    keys = sorted(set(ia) & set(ib))
    a = np.array([ia[k]["outcome"] == outcome for k in keys])
    b = np.array([ib[k]["outcome"] == outcome for k in keys])
    d = b.astype(float) - a
    lo, hi = bootstrap(d) if len(d) else (np.nan, np.nan)
    return {"diff": float(d.mean()) if len(d) else np.nan, "lo": lo, "hi": hi, "p": mcnemar(a, b) if len(d) else 1.0,
            "n": len(keys)}


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}"


WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")


def words(n):
    """A count as a word in running text (numbers up to twelve)."""
    return WORDS[n] if 0 <= n < len(WORDS) else str(n)


def signed(x, digits=0):
    out = f"{100 * x:+.{digits}f}"
    for extra in (1, 2):  # (a value that rounds to zero keeps its sign with up to two more decimals)
        if float(out) != 0:
            break
        out = f"{100 * x:+.{digits + extra}f}"
    if float(out) == 0:
        return f"{0:.{digits}f}"
    return out.replace("-", "$-$")


def p_digits(p):
    """A p-value's digits: two decimals, or three below 0.01 and where two would hide the side of 0.05."""
    return f"{p:.3f}" if p < 0.01 or 0.045 <= p < 0.055 else f"{p:.2f}"


def fmt_p(p):
    """A p-value for a table cell or a macro inside math ("$<$0.001" stands alone in a cell)."""
    return "$<$0.001" if p < 0.001 else p_digits(p)


def p_expr(p, sub=""):
    """A p-value as a complete expression for running text ("$p < 0.001$", "$p = 0.04$"; ``sub``: e.g. Holm)."""
    lhs = f"p_{{\\text{{{sub}}}}}" if sub else "p"
    return f"${lhs} < 0.001$" if p < 0.001 else f"${lhs} = {p_digits(p)}$"


class Writer:
    def __init__(self, out):
        self.out = out
        self.macros = {}
        os.makedirs(os.path.join(out, "numbers"), exist_ok=True)
        os.makedirs(os.path.join(out, "tables"), exist_ok=True)
        os.makedirs(os.path.join(out, "figures"), exist_ok=True)

    def macro(self, name, value):
        self.macros[name] = value

    def table(self, name, rows):
        with open(os.path.join(self.out, "tables", name), "w") as fh:
            fh.write("\n".join(rows) + "\n")

    def close(self):
        import re

        used, tables = set(), set()
        papers = [self.out] + [os.path.join(os.path.dirname(self.out), d) for d in os.listdir(os.path.dirname(self.out))
                               if os.path.realpath(os.path.join(os.path.dirname(self.out), d, "numbers"))
                               == os.path.realpath(os.path.join(self.out, "numbers"))
                               and os.path.join(os.path.dirname(self.out), d) != self.out]  # (drafts sharing these numbers)
        for root, _, files in (entry for paper in papers for entry in os.walk(paper)):
            for f in files:
                if f.endswith(".tex") and "numbers" not in root:
                    text = open(os.path.join(root, f)).read()
                    used |= set(re.findall(r"\\((?:" + "|".join(MACRO_PREFIXES) + r")[A-Za-z]*)", text))
                    # (in the supplement, \rows reads supp/tables and \mrows the generated tables/)
                    pattern = r"\\mrows\{tables/([\w.-]+\.tex)\}" if "supp" in root else r"\\m?rows\{tables/([\w.-]+\.tex)\}"
                    tables |= set(re.findall(pattern, text))
        for name in tables:  # (a placeholder row for tables whose runs are still missing, so that the paper compiles)
            if not os.path.exists(os.path.join(self.out, "tables", name)):
                self.table(name, ["\\tbd{pending} \\\\"])
        with open(os.path.join(self.out, "numbers", "macros.tex"), "w") as fh:
            fh.write("% generated by scripts/bench/cvpr_numbers.py -- do not edit\n")
            fh.write("\\newcommand{\\tbd}[1]{\\textcolor{red}{#1}}\n")
            for k, v in sorted(self.macros.items()):
                fh.write(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}\n")
            for k in sorted(used - set(self.macros)):  # (expected but not computed yet: the run is still missing)
                fh.write(f"\\newcommand{{\\{k}}}{{\\tbd{{?}}\\xspace}}\n")


def main_grid(w):
    """Section 5.1: the native-interface results and contact attribution of the main grid (logs/bench/report)."""
    res_path = os.path.join(LOGS, "bench", "report", "results.json")
    con_path = os.path.join(LOGS, "bench", "report", "contacts.json")
    if not (os.path.exists(res_path) and os.path.exists(con_path)):
        return
    res, con = json.load(open(res_path)), json.load(open(con_path))
    goal_eps = Data(["bench"])
    for label, tag in (("qwen3.5-27b-vlmnav", "Best"), ("goal_seeker", "GoalSeeker"), ("rl_teacher", "Teacher")):
        eps = sum((goal_eps.eps(label, s_, "goal", {1, 2, 3}) for s_ in ("sidewalk", "crossing")), [])
        metres = sum(e.get("path_len", 0.0) for e in eps)
        if metres > 0:
            contacts = sum(e["outcome"] == "pedestrian_collision" for e in eps)
            w.macro(f"numPedPerTenGoal{tag}", f"{10 * contacts / metres:.2f}")
    tc = [con[f"rl_teacher|{s_}"] for s_ in ("sidewalk", "crossing") if f"rl_teacher|{s_}" in con]
    n_t = sum(len(goal_eps.eps("rl_teacher", s_, "goal", {1, 2, 3})) for s_ in ("sidewalk", "crossing"))
    if tc and n_t:  # (contacts in which the person, not the robot, closed the gap, per episode)
        k = sum(round((1 - c["robot_closed"][0]) * c["contacts"]) for c in tc)
        w.macro("numTeacherPersonClosed", f"{pct(k / n_t)}\\%")
    references = {"forward", "goal_seeker", "idle", "rl_teacher", "vlmnav_rule"}
    w.macro("numControllers", str(len({k.split("|")[0] for k in res} - references)))
    for label, tag in (("qwen3.5-27b-vlmnav", "Best"), ("forward", "Straight")):  # (contacts of both setups pooled)
        cells = [con[f"{label}|{s}"] for s in ("sidewalk", "crossing") if f"{label}|{s}" in con]
        n = sum(c["contacts"] for c in cells)
        for key, name in (("in_view", "InView"), ("robot_closed", "RobotClosed")):
            k = sum(round(c[key][0] * c["contacts"]) for c in cells)
            lo, hi = wilson(k, n)
            w.macro(f"num{name}{tag}", f"{pct(k / n)}\\%")
            w.macro(f"num{name}{tag}CI", f"[{pct(lo)}, {pct(hi)}]")
        w.macro(f"numContacts{tag}", str(n))
    t = {s: res[f"rl_teacher|{s}|goal|render"] for s in ("sidewalk", "crossing")}
    w.macro("numTeacherSidewalk", f"{pct(t['sidewalk']['goal_reached_rate'])}\\%")
    w.macro("numTeacherCrossing", f"{pct(t['crossing']['goal_reached_rate'])}\\%")
    fm = res["qwen3.5-27b-vlmnav|sidewalk|goal|render"]
    straight = res["forward|sidewalk|language|render"]
    w.macro("numBestPedPerTen", f"{fm['ped_per10m']:.2f}")
    w.macro("numFlashNamedSidewalkGoal", f"{pct(res['qwen3.8-flash|sidewalk|goal|render']['goal_reached_rate'])}\\%")
    w.macro("numGoalSeekerSidewalk", f"{pct(res['goal_seeker|sidewalk|goal|render']['goal_reached_rate'])}\\%")
    data = Data(["bench"])
    best = sum((data.eps("qwen3.5-27b-vlmnav", s, t, {1, 2, 3}) for s in ("sidewalk", "crossing")
                for t in ("goal", "language")), [])
    r = rate(best)
    w.macro("numBestVLMnav", f"{pct(r[0])}\\%")
    w.macro("numBestVLMnavCI", f"[{pct(r[1])}, {pct(r[2])}]")
    # what the best model fails by, with its named actions and with VLMnav's arrows (four cells pooled)
    for label, tag in (("qwen3.5-27b", "Native"), ("qwen3.5-27b-vlmnav", "VLMnav")):
        eps = sum((data.eps(label, s, t, {1, 2, 3}) for s in ("sidewalk", "crossing") for t in ("goal", "language")), [])
        for o, short in (("pedestrian_collision", "Ped"), ("obstacle_collision", "Struct")):
            q = rate(eps, o)
            w.macro(f"num{tag}{short}Best", f"{pct(q[0])}\\%")
            w.macro(f"num{tag}{short}BestCI", f"[{pct(q[1])}, {pct(q[2])}]")
    w.macro("numStraightPedPerTen", f"{straight['ped_per10m']:.2f}")
    w.macro("numTeacherPedPerTen", f"{t['sidewalk']['ped_per10m']:.2f}")
    # each controller's most common failure (main evaluation, all its cells pooled): structure contact through the
    # native interfaces, pedestrian contact with VLMnav's arrows?
    controllers = sorted({k.split("|")[0] for k in res} - references)
    failures = ("pedestrian_collision", "obstacle_collision", "roadway", "time_out", "fall")
    top = {}
    for label in controllers:
        eps = sum((data.eps(label, s, t, {1, 2, 3}) for s in ("sidewalk", "crossing") for t in ("goal", "language")), [])
        counts = {o: sum(e["outcome"] == o for e in eps) for o in failures}
        top[label] = max(counts, key=counts.get) if eps else None
    native = [c for c in controllers if not c.endswith("-vlmnav")]
    vlm = [c for c in controllers if c.endswith("-vlmnav")]
    general = [c for c in vlm if c.startswith(("qwen", "gemma"))]
    w.macro("numNative", str(len(native)))
    w.macro("numNativeStructTop", str(sum(top[c] == "obstacle_collision" for c in native)))  # (a numeral: "10 of the 13")
    w.macro("numVLMnavModels", words(len(vlm)))
    w.macro("numVLMnavPedTop", words(sum(top[c] == "pedestrian_collision" for c in vlm)))
    w.macro("numGeneralModels", words(len(general)))
    w.macro("numGeneralPedTop", words(sum(top[c] == "pedestrian_collision" for c in general)))
    k_ped = sum(top[c] == "pedestrian_collision" for c in general)  # ("all six" or "five of the six")
    w.macro("numGeneralPedTopPhrase", f"all {words(len(general))}" if k_ped == len(general) else
            f"{words(k_ped)} of the {words(len(general))}")
    print("[main_grid] most common failure:", {c: top[c] for c in controllers})


_FACT_CACHE = {}


def factorial_rows(track="goal", models=tuple(MODELS)):
    """One row per episode of the factorial runs (labels ``<model>_f<6 bits>`` under logs/bench_fact)."""
    path = os.path.join(LOGS, "bench_fact")
    if not os.path.isdir(path):
        return []
    if path not in _FACT_CACHE:
        _FACT_CACHE[path] = load(path)
    rows = []
    for (label, setup, tr, frames), eps in _FACT_CACHE[path].items():
        model, _, code = label.rpartition("_f")
        if model not in models or len(code) != 6 or set(code) - {"0", "1"} or tr != track:
            continue
        for e in eps:
            rows.append({"model": model, "setup": setup, "bits": tuple(int(c) for c in code), "outcome": e["outcome"],
                         "scenario": (model, setup, e["seed"], e["env"])})
    return rows


def cluster_bootstrap(values, clusters, n=10000, seed=0):
    """95% bootstrap interval of a mean over clusters of paired differences (an episode's scene is shared by its goal and
    language tracks, so pooled tracks are resampled by scene)."""
    groups = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[c].append(v)
    sums = np.array([sum(g) for g in groups.values()], float)
    counts = np.array([len(g) for g in groups.values()], float)
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(n, len(sums)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))


def cluster_perm_p(values, clusters, n=20000, seed=0):
    """Two-sided p-value of a paired permutation test at the level of clusters: the two conditions are swapped for all
    episodes of a scene at once (an episode's goal and language tracks share its scene), i.e. each scene's summed
    difference flips sign as a whole."""
    groups = defaultdict(float)
    for v, c in zip(values, clusters):
        groups[c] += float(v)
    sums = np.array(list(groups.values()))
    obs = abs(sums.sum())
    signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=(n, len(sums)))
    return float((1 + np.sum(np.abs(signs @ sums) >= obs - 1e-9)) / (n + 1))


def pooled_paired(data, a_label, b_label, outcome="goal_reached", track="goal", seeds=None,
                  setups=("sidewalk", "crossing")):
    """Paired difference b - a in an outcome's rate over the episodes both ran, pooled over setups (and over both tracks
    when ``track`` is None, with a scene-cluster bootstrap CI and a scene-level permutation p; otherwise a bootstrap CI
    and an exact McNemar p)."""
    hit = outcome if callable(outcome) else (lambda e: e["outcome"] == outcome)  # (an outcome or a predicate)
    a, b, scenes = [], [], []
    for setup in setups:
        for t in (track,) if track else ("goal", "language"):
            ia = {(e["seed"], e["env"]): e for e in data.eps(a_label, setup, t, seeds)}
            ib = {(e["seed"], e["env"]): e for e in data.eps(b_label, setup, t, seeds)}
            keys = sorted(set(ia) & set(ib))
            a += [hit(ia[k]) for k in keys]
            b += [hit(ib[k]) for k in keys]
            scenes += [(setup,) + k for k in keys]
    if not a:
        return None
    a, b = np.array(a), np.array(b)
    d = b.astype(float) - a
    lo, hi = cluster_bootstrap(d, scenes) if not track else bootstrap(d)
    return {"diff": float(d.mean()), "lo": lo, "hi": hi, "n": len(d),
            "p": cluster_perm_p(d, scenes) if not track else mcnemar(a, b)}


FACT_NAMES = {"prompt": "Avoidance prompt", "rate": "Decision rate (0.5\\,s)", "anticipation": "Anticipation",
              "clearance": "Clearance", "map": "Roadway map", "moves": "Steps"}


def _effect_cell(eff, o, f, ci=False):
    r = next((x for x in eff[o] if x["factor"] == f), None)
    if r is None:
        return "--"
    star = "$^\\ast$" if r["p_holm"] < 0.05 else ""
    return f"{signed(r['effect'], 1)}{star}" + (f" \\scriptsize[{signed(r['lo'], 0)}, {signed(r['hi'], 0)}]" if ci else "")


def lang_factorial_part(w, goal_eff):
    """Supplement: the same 16 configurations on the language track (both models, test seeds): main effects next to
    the goal track's."""
    rows = factorial_rows("language")
    n_configs = len({(r["model"], r["bits"]) for r in rows})
    if n_configs < 32:
        return
    eff = effects(rows, cluster=EPISODE)
    table = []
    for f in FACTORS:
        table.append(f"{FACT_NAMES[f]} & " + " & ".join(_effect_cell(e, o, f) for o in ("goal_reached", "pedestrian_collision")
                                                        for e in (goal_eff, eff)) + " \\\\")
        for o in OUT_KEYS:
            r = next(x for x in eff[o] if x["factor"] == f)
            w.macro(f"factLang{f.capitalize()}{SHORT[o]}", signed(r["effect"], 1))
            if o == "goal_reached":
                w.macro(f"factLang{f.capitalize()}SuccCI", f"[{signed(r['lo'], 1)}, {signed(r['hi'], 1)}]")
    w.table("factorial_lang.tex", table)
    w.macro("numLangFactorialEpisodes", f"{len(rows):,}".replace(",", "{,}"))
    for o, res in eff.items():
        for r in res:
            w.macro(f"factLang{r['factor'].capitalize()}{SHORT[o]}CI", f"[{signed(r['lo'], 1)}, {signed(r['hi'], 1)}]")
            w.macro(f"factLang{r['factor'].capitalize()}{SHORT[o]}P", p_digits(r["p_holm"]))
    for key, model in (("Qwen", "qwen3.5-27b-vlmnav"), ("Gemma", "gemma-4-31b-vlmnav")):
        for r in effects([r_ for r_ in rows if r_["model"] == model], cluster=EPISODE)["goal_reached"]:
            w.macro(f"factLang{r['factor'].capitalize()}Succ{key}", signed(r["effect"], 1))
            w.macro(f"factLang{r['factor'].capitalize()}Succ{key}CI", f"[{signed(r['lo'], 1)}, {signed(r['hi'], 1)}]")
    for f, o in (("anticipation", "pedestrian_collision"), ("clearance", "obstacle_collision"), ("map", "roadway")):
        k = FACTORS.index(f)  # (the failure each component addresses, in the eight configurations without and with it)
        for state, tag in ((0, "Off"), (1, "On")):
            w.macro(f"factLang{f.capitalize()}{SHORT[o]}{tag}",
                    f"{pct(np.mean([r['outcome'] == o for r in rows if r['bits'][k] == state]), 1)}\\%")
    # the map's effect on success minus anticipation's, within each episode and averaged over the models (t-interval over
    # episodes; not in the analysis plan, so unadjusted and exploratory)
    from scipy import stats as _stats

    by_scn = defaultdict(list)
    for r in rows:
        by_scn[r["scenario"]].append(r)

    def contrast(k):
        return {s: np.mean([x["outcome"] == "goal_reached" for x in v if x["bits"][k]])
                - np.mean([x["outcome"] == "goal_reached" for x in v if not x["bits"][k]]) for s, v in by_scn.items()}

    cm, ca = contrast(FACTORS.index("map")), contrast(FACTORS.index("anticipation"))
    groups = defaultdict(list)
    for s in sorted(cm):
        groups[EPISODE(s)].append(cm[s] - ca[s])
    d = np.array([np.mean(v) for v in groups.values()])
    se = d.std(ddof=1) / np.sqrt(len(d))
    t_ = _stats.t.ppf(0.975, len(d) - 1)
    w.macro("factLangMapLead", signed(d.mean(), 1))
    w.macro("factLangMapLeadCI", f"[{signed(d.mean() - t_ * se, 1)}, {signed(d.mean() + t_ * se, 1)}]")
    w.macro("factLangMapLeadP", p_expr(2 * _stats.t.sf(abs(d.mean() / se), len(d) - 1)))
    print(f"[factorial] language track: map minus anticipation on success {100 * d.mean():+.1f} points over {len(d)} "
          f"episodes")


def rule_factorial_part(w, goal_eff):
    """Section 5.4 and supplement: the four components the fixed rule can use (rate, anticipation, clearance, map) in a
    full 2^4 factorial on the goal track's test seeds, next to the models' main effects."""
    rows = factorial_rows("goal", models=("vlmnav-rule",))
    if len({r["bits"] for r in rows}) < 16:
        return
    eff = effects(rows, cluster=EPISODE)  # (the prompt and the steps do not vary for the rule and are skipped)
    table = []
    for f in FACTORS:
        if not any(x["factor"] == f for x in eff["goal_reached"]):
            continue
        table.append(f"{FACT_NAMES[f]} & " + " & ".join(_effect_cell(e, o, f) for o in ("goal_reached", "pedestrian_collision")
                                                        for e in (goal_eff, eff)) + " \\\\")
        for o in OUT_KEYS:
            r = next(x for x in eff[o] if x["factor"] == f)
            w.macro(f"factRule{f.capitalize()}{SHORT[o]}", signed(r["effect"], 1))
            if o == "goal_reached":
                w.macro(f"factRule{f.capitalize()}SuccCI", f"[{signed(r['lo'], 1)}, {signed(r['hi'], 1)}]")
    w.table("factorial_rule.tex", table)
    w.macro("numRuleFactorialEpisodes", f"{len(rows):,}".replace(",", "{,}"))
    # does a component help the rule more than the models? Per episode, the rule's contrast minus the models' (averaged
    # over the two models), t-interval over the episodes both designs share
    from scipy import stats as _stats

    models_rows = factorial_rows("goal")

    def contrasts(rs, k):
        by = defaultdict(list)
        for r in rs:
            by[r["scenario"]].append(r)
        out = defaultdict(list)
        for scn, v in by.items():
            on = [x["outcome"] == "goal_reached" for x in v if x["bits"][k]]
            off = [x["outcome"] == "goal_reached" for x in v if not x["bits"][k]]
            if on and off:
                out[EPISODE(scn)].append(np.mean(on) - np.mean(off))
        return {e: np.mean(v) for e, v in out.items()}

    for f in ("rate", "anticipation", "clearance", "map"):
        k = FACTORS.index(f)
        cr, cm = contrasts(rows, k), contrasts(models_rows, k)
        keys = sorted(set(cr) & set(cm))
        if len(keys) < 100:
            continue
        d = np.array([cr[e] - cm[e] for e in keys])
        se = d.std(ddof=1) / np.sqrt(len(d))
        t_ = _stats.t.ppf(0.975, len(d) - 1)
        w.macro(f"factRuleVsModels{f.capitalize()}", signed(d.mean(), 1))
        w.macro(f"factRuleVsModels{f.capitalize()}CI", f"[{signed(d.mean() - t_ * se, 1)}, {signed(d.mean() + t_ * se, 1)}]")
        w.macro(f"factRuleVsModels{f.capitalize()}P", p_expr(2 * _stats.t.sf(abs(d.mean() / se), len(d) - 1)))


SENS = (("h1", "$H = 1$\\,s"), ("h3", "$H = 3$\\,s"), ("g04", "$g = 0.4$\\,m"), ("g08", "$g = 0.8$\\,m"))


def sens_part(w):
    """Supplement: the anticipation horizon H (1 and 3 s instead of 2 s) and the required gap g (0.4 and 0.8 m instead of
    0.6 m) of the full interface, paired against the factorial's full configuration (goal track, test seeds, setups
    pooled)."""
    data = Data(["bench_fact", "bench_sens"])
    rows, succ, ped = [], [], []
    for var, desc in SENS:
        cells = []
        for m in MODELS:
            b = sum((data.eps(f"{m}_full-{var}", s, "goal") for s in ("sidewalk", "crossing")), [])
            ps = pooled_paired(data, f"{m}_f111111", f"{m}_full-{var}")
            pp = pooled_paired(data, f"{m}_f111111", f"{m}_full-{var}", "pedestrian_collision")
            if not b or ps is None:
                cells.append("-- & --")
                continue
            succ.append((ps, m, desc))
            ped.append((pp, m, desc))
            if var == "h3":  # (the longer horizon, per model, for the main text)
                short = "Qwen" if m.startswith("qwen") else "Gemma"
                w.macro(f"sensHthree{short}Succ", signed(ps["diff"]))
                w.macro(f"sensHthree{short}SuccCI", f"[{signed(ps['lo'])}, {signed(ps['hi'])}]")
                w.macro(f"sensHthree{short}Ped", signed(pp["diff"]))
                w.macro(f"sensHthree{short}PedCI", f"[{signed(pp['lo'])}, {signed(pp['hi'])}]")
            cells.append(f"{pct(rate(b)[0])} ({signed(ps['diff'])} \\scriptsize[{signed(ps['lo'])}, {signed(ps['hi'])}]"
                         f"\\normalsize) & {pct(rate(b, 'pedestrian_collision')[0])} ({signed(pp['diff'])})")
        rows.append(f"{desc} & " + " & ".join(cells) + " \\\\")
    if not succ:
        return
    ref = []
    for m in MODELS:
        a = sum((data.eps(f"{m}_f111111", s, "goal") for s in ("sidewalk", "crossing")), [])
        ref.append(f"{pct(rate(a)[0])} & {pct(rate(a, 'pedestrian_collision')[0])}")
    w.table("sens.tex", ["$H = 2$\\,s, $g = 0.6$\\,m (default) & " + " & ".join(ref) + " \\\\", "\\midrule"] + rows)
    for key, vals in (("Succ", succ), ("Ped", ped)):
        big = max(vals, key=lambda v: abs(v[0]["diff"]))
        w.macro(f"sensMax{key}", f"{signed(big[0]['diff'])} [{signed(big[0]['lo'])}, {signed(big[0]['hi'])}]")
        w.macro(f"sensMax{key}Which", f"{MODELS[big[1]]}, {big[2]}")
        k_sig = int(sum(p_adj < 0.05 for p_adj in holm([v[0]["p"] for v in vals])))
        w.macro(f"sensSig{key}", words(k_sig))
        what = "success" if key == "Succ" else "pedestrian contact"
        w.macro(f"sensSig{key}Text", f"none of the {words(len(vals))} changes in {what} is significant" if k_sig == 0
                else f"{words(k_sig)} of the {words(len(vals))} changes in {what} "
                     f"{'is' if k_sig == 1 else 'are'} significant")
    w.macro("sensComparisons", words(len(succ)))


def EPISODE(scenario):
    """The cluster of a factorial scenario (model, setup, seed, robot): the episode, which both models play."""
    return scenario[1:]


def factorial_part(w, track_filter="goal"):
    """Section 5.2: main effects of the six components (both models pooled, intervals over episodes; per model in the
    supplement)."""
    rows = factorial_rows(track_filter)
    if not rows:
        return None
    configs = {(r["model"], r["bits"]) for r in rows}
    if len(configs) < 32:
        w.macro("numFactorialComplete", f"\\tbd{{{len(configs)}/32 configurations}}")
    eff = effects(rows, cluster=EPISODE)
    configs_figure(w, rows)
    w.macro("numFactorialScenarios", str(len({r["scenario"] for r in rows})))
    w.macro("numFactorialClusters", str(len({EPISODE(r["scenario"]) for r in rows})))
    corner = defaultdict(dict)  # (the full interface against plain VLMnav within the factorial's runs)
    for r in rows:
        if r["bits"] in ((0,) * 6, (1,) * 6):
            corner[r["scenario"]][r["bits"]] = float(r["outcome"] == "goal_reached")
    w.macro("factCornerLift", signed(np.mean([v[(1,) * 6] - v[(0,) * 6] for v in corner.values() if len(v) == 2]), 1))
    for f, o in (("anticipation", "pedestrian_collision"), ("clearance", "obstacle_collision"), ("map", "roadway")):
        k = FACTORS.index(f)  # (the failure each component addresses, in the eight configurations without and with it)
        for state, tag in ((0, "Off"), (1, "On")):
            w.macro(f"fact{f.capitalize()}{SHORT[o]}{tag}",
                    f"{pct(np.mean([r['outcome'] == o for r in rows if r['bits'][k] == state]), 1)}\\%")
    for o, res in eff.items():
        for r in res:
            w.macro(f"fact{r['factor'].capitalize()}{SHORT[o]}CI", f"[{signed(r['lo'], 1)}, {signed(r['hi'], 1)}]")
    for key, sel in (("Qwen", lambda r: r["model"] == "qwen3.5-27b-vlmnav"),
                     ("Gemma", lambda r: r["model"] == "gemma-4-31b-vlmnav"),
                     ("Sidewalk", lambda r: r["setup"] == "sidewalk"), ("Crossing", lambda r: r["setup"] == "crossing")):
        for o, res in effects([r for r in rows if sel(r)], cluster=EPISODE).items():
            for r in res:
                w.macro(f"fact{r['factor'].capitalize()}{SHORT[o]}{key}", signed(r["effect"], 1))
                if o == "goal_reached":
                    w.macro(f"fact{r['factor'].capitalize()}Succ{key}P", p_digits(r["p_holm"]))
                    w.macro(f"fact{r['factor'].capitalize()}Succ{key}CI",
                            f"[{signed(r['lo'], 1)}, {signed(r['hi'], 1)}]")
    # do the models differ in what a component does for them? (Qwen minus Gemma, paired by episode; Holm over six)
    from scipy import stats as _stats

    diffs, pvals = {}, []
    for k, f in enumerate(FACTORS):
        per = defaultdict(dict)
        for r in rows:
            cell = per[(EPISODE(r["scenario"]), r["model"])]
            cell.setdefault(r["bits"][k], []).append(r["outcome"] == "goal_reached")
        d = []
        for (ep, m), v in per.items():
            if m != "qwen3.5-27b-vlmnav" or (ep, "gemma-4-31b-vlmnav") not in per:
                continue
            g = per[(ep, "gemma-4-31b-vlmnav")]
            if all(len(x) for x in (v.get(1, []), v.get(0, []), g.get(1, []), g.get(0, []))):
                d.append((np.mean(v[1]) - np.mean(v[0])) - (np.mean(g[1]) - np.mean(g[0])))
        if len(d) > 2:
            d = np.array(d)
            se = d.std(ddof=1) / np.sqrt(len(d))
            diffs[f] = (d.mean(), se, len(d))
            pvals.append(2 * _stats.t.sf(abs(d.mean() / se), len(d) - 1))
    listing = []
    for (f, (m_, se, n_)), p_adj in zip(diffs.items(), holm(pvals) if pvals else []):
        t_ = _stats.t.ppf(0.975, n_ - 1)
        w.macro(f"factModelDiff{f.capitalize()}", signed(m_, 1))
        w.macro(f"factModelDiff{f.capitalize()}CI", f"[{signed(m_ - t_ * se, 1)}, {signed(m_ + t_ * se, 1)}]")
        w.macro(f"factModelDiff{f.capitalize()}P", p_digits(p_adj))
        listing.append(f"{FACT_NAMES[f].split(' (')[0].lower()} {signed(m_, 1)} [{signed(m_ - t_ * se, 1)}, "
                       f"{signed(m_ + t_ * se, 1)}] ({p_expr(p_adj, 'Holm')})")
    if listing:
        w.macro("factModelDiffList", "; ".join(listing))
    # is anticipation's effect on success larger than the next largest? (the difference of the two contrasts within each
    # episode, averaged over the models; t-interval over episodes, not adjusted)
    by_scn = defaultdict(list)
    for r in rows:
        by_scn[r["scenario"]].append(r)

    def contrast(k):
        return {s: np.mean([x["outcome"] == "goal_reached" for x in v if x["bits"][k]])
                - np.mean([x["outcome"] == "goal_reached" for x in v if not x["bits"][k]]) for s, v in by_scn.items()}

    succ = {r["factor"]: r["effect"] for r in eff["goal_reached"]}
    nxt = max((f for f in FACTORS if f != "anticipation"), key=lambda f: succ[f])
    ca = contrast(FACTORS.index("anticipation"))
    leads = {}  # (anticipation's effect minus each other component's, per episode; Holm over the five)
    for f in FACTORS:
        if f == "anticipation":
            continue
        cn = contrast(FACTORS.index(f))
        groups = defaultdict(list)
        for s in ca:
            groups[EPISODE(s)].append(ca[s] - cn[s])
        d = np.array([np.mean(v) for v in groups.values()])
        se = d.std(ddof=1) / np.sqrt(len(d))
        leads[f] = (d.mean(), se, len(d), 2 * _stats.t.sf(abs(d.mean() / se), len(d) - 1))
    lead_holm = dict(zip(leads, holm([v[3] for v in leads.values()])))
    m_, se, n_, _ = leads[nxt]
    t_ = _stats.t.ppf(0.975, n_ - 1)
    w.macro("factAnticipationLead", signed(m_, 1))
    w.macro("factAnticipationLeadCI", f"[{signed(m_ - t_ * se, 1)}, {signed(m_ + t_ * se, 1)}]")
    w.macro("factAnticipationLeadName", {"prompt": "the prompt's", "rate": "the decision rate's",
                                         "clearance": "clearance's", "map": "the map's", "moves": "the steps'"}[nxt])
    w.macro("factAnticipationLeadPHolm", p_digits(lead_holm[nxt]))
    w.macro("factAnticipationLeadSig", words(sum(p_ < 0.05 for p_ in lead_holm.values())))
    for f, (m2, se2, n2, _) in leads.items():
        t2 = _stats.t.ppf(0.975, n2 - 1)
        w.macro(f"factAnticipationLeadOver{f.capitalize()}", signed(m2, 1))
        w.macro(f"factAnticipationLeadOver{f.capitalize()}CI", f"[{signed(m2 - t2 * se2, 1)}, {signed(m2 + t2 * se2, 1)}]")
        w.macro(f"factAnticipationLeadOver{f.capitalize()}PHolm", p_digits(lead_holm[f]))
    print("[factorial] anticipation's lead over each component (points, Holm p):",
          {f: (round(100 * v[0], 1), round(lead_holm[f], 3)) for f, v in leads.items()})
    names = {"prompt": "Avoidance prompt", "rate": "Decision rate (0.5\\,s)", "anticipation": "Anticipation",
             "clearance": "Clearance", "map": "Roadway map", "moves": "Steps"}
    table = []
    for k, f in enumerate(FACTORS):
        cells = []
        for o in OUT_KEYS:
            r = next(x for x in eff[o] if x["factor"] == f)
            star = "$^\\ast$" if r["p_holm"] < 0.05 else ""
            cells.append(f"{signed(r['effect'], 1)}{star} \\scriptsize[{signed(r['lo'], 0)}, {signed(r['hi'], 0)}]")
            w.macro(f"fact{f.capitalize()}{SHORT[o]}", signed(r["effect"], 1))
        table.append(f"{names[f]} & " + " & ".join(cells) + " \\\\")
    w.table("factorial.tex", table)
    for key, value, short in (("model", "qwen3.5-27b-vlmnav", "qwen"), ("model", "gemma-4-31b-vlmnav", "gemma"),
                              ("setup", "sidewalk", "sidewalk"), ("setup", "crossing", "crossing")):
        sub = [r for r in rows if r[key] == value]
        if len({r["bits"] for r in sub}) < 16:
            continue
        e_m = effects(sub, cluster=EPISODE)
        trows = []
        for f in FACTORS:
            cells = []
            for o in OUT_KEYS:
                r = next(x for x in e_m[o] if x["factor"] == f)
                star = "$^\\ast$" if r["p_holm"] < 0.05 else ""
                cells.append(f"{signed(r['effect'], 1)}{star} \\scriptsize[{signed(r['lo'], 0)}, {signed(r['hi'], 0)}]")
            trows.append(f"{names[f]} & " + " & ".join(cells) + " \\\\")
        w.table(f"factorial_{short}.tex", trows)
    w.macro("numFactorialEpisodes", f"{len(rows):,}".replace(",", "{,}"))
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["bits"]][r["model"]].append(r["outcome"])
    trows = []
    for bits in sorted(by, key=lambda b: (sum(b), b)):
        marks = " & ".join("$\\bullet$" if b else "$\\circ$" for b in bits)
        cells = []
        for m in MODELS:
            outs = by[bits].get(m, [])
            cells.append(pct(np.mean([o == "goal_reached" for o in outs])) if outs else "--")
        pooled = sum((by[bits][m] for m in MODELS), [])
        cells += [pct(np.mean([o == k for o in pooled])) for k in OUT_KEYS[1:]]
        trows.append(f"{marks} & " + " & ".join(cells) + " \\\\")
    w.table("configs.tex", trows)
    short = {"prompt": "P", "rate": "R", "anticipation": "A", "clearance": "C", "map": "M", "moves": "S"}
    # the analysis plan's model (random intercept per episode, shared by the two models), against the linear contrasts
    glmm = glmm_effects(rows, cluster=lambda r: (r["setup"], r["scenario"][2], r["scenario"][3]))
    gtable, diffs, agree, total, conv = [], [], 0, 0, True
    for f in FACTORS:
        gtable.append(f"{names[f]} & " + " & ".join(_effect_cell(glmm, o, f, ci=True) for o in OUT_KEYS) + " \\\\")
        for o in OUT_KEYS:
            g, lin = (next(x for x in res[o] if x["factor"] == f) for res in (glmm, eff))
            diffs.append(abs(g["effect"] - lin["effect"]))
            agree += (g["p_holm"] < 0.05) == (lin["p_holm"] < 0.05)
            total += 1
            conv &= g["converged"]
    w.table("factorial_glmm.tex", gtable)
    w.macro("factGlmmMaxDiff", f"{max(math.ceil(1000 * max(diffs)) / 10, 0.1):.1f}")  # (rounded up: "within ...")
    w.macro("factGlmmAgree", f"{agree} of {total}")
    if not conv:
        w.macro("factGlmmWarning", "\\tbd{a fit did not converge}")
    irows, inter = [], interactions(rows, cluster=EPISODE)
    w.macro("factMaxInteraction", f"{100 * max(abs(r['effect']) for r in inter):.1f}")
    w.macro("factSigInteractions", words(sum(r["p_holm"] < 0.05 for r in inter)))
    for r in inter:
        pairs = [pair.split(" x ") for pair in r["chain"].split(" = ")]
        key = "factInter" + short[pairs[0][0]] + short[pairs[0][1]]  # (named by the chain's first pair)
        w.macro(key, signed(r["effect"], 1))
        w.macro(key + "CI", f"[{signed(r['lo'], 1)}, {signed(r['hi'], 1)}]")
        w.macro(key + "P", p_digits(r["p_holm"]))
        chain = " = ".join(f"{short[u]}$\\times${short[v]}" for u, v in pairs)
        irows.append(f"{chain} & {signed(r['effect'], 1)} & [{signed(r['lo'], 1)}, {signed(r['hi'], 1)}] & "
                     f"{fmt_p(r['p_holm'])} \\\\")
    w.table("interactions.tex", irows)
    return eff


def plain_label(data, m, setup, track, seeds=None):
    """The plain VLMnav run paired with a model's interface runs: the run on the same server configuration (the
    factorial's plain corner for the two factorial models, the E2 rerun for the others) where it exists, else the main
    evaluation's run (also reported as a check)."""
    for label in (f"{m}_f000000", f"{m}_plain"):
        if len(data.eps(label, setup, track, seeds)) >= 90:
            return label
    return m


def test_part(w):
    """Sections 5.2-5.4: the full interface on the test set against the plain models, the earlier stack, the rule picker
    with the same interface and the privileged policy, per cell."""
    data = Data(["bench", "bench_test", "bench_teacher_dummy", "bench_fact", "bench_students"])
    if not data.eps(f"qwen3.5-27b-vlmnav_{FULL}", "sidewalk", "goal"):
        return None
    seeds = {1, 2, 3}
    rows, lifts, rule_gaps, ci_rows = [], [], [], []
    for setup in ("sidewalk", "crossing"):
        for track in ("goal", "language"):
            rule = data.eps("vlmnav-rule_full", setup, track, seeds)
            teacher = data.eps("rl_teacher", setup, track, seeds) if track == "goal" else []
            cell, ci_cell = [], []
            for m, short in zip(MODELS, ("Qwen", "Gemma")):
                base = data.eps(plain_label(data, m, setup, track, seeds), setup, track, seeds)
                full = data.eps(f"{m}_{FULL}", setup, track, seeds)
                p = paired(base, full)
                lifts.append(p["diff"])
                ci_cell.append(f"{signed(p['diff'])} \\scriptsize[{signed(p['lo'])}, {signed(p['hi'])}]\\normalsize")
                rule_gaps.append(paired(rule, full)["diff"])
                cell.append(f"{pct(rate(base)[0])} $\\rightarrow$ \\textbf{{{pct(rate(full)[0])}}}")
                if teacher:  # (with the interface against the privileged policy, same episodes)
                    q = paired(teacher, full)
                    w.macro(f"testVsTeacher{setup.capitalize()}{short}", signed(q["diff"]))
                    w.macro(f"testVsTeacher{setup.capitalize()}{short}CI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")
                    w.macro(f"testVsTeacher{setup.capitalize()}{short}P", p_digits(q["p"]))
                    q = paired(teacher, full, "pedestrian_collision")
                    w.macro(f"testVsTeacher{setup.capitalize()}{short}Ped", signed(q["diff"]))
                    w.macro(f"testVsTeacher{setup.capitalize()}{short}PedCI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")
                    w.macro(f"testVsTeacher{setup.capitalize()}{short}PedP", p_expr(q["p"]))
                    w.macro(f"testPed{setup.capitalize()}{short}", f"{pct(rate(full, 'pedestrian_collision')[0])}\\%")
                    w.macro(f"testPedTeacher{setup.capitalize()}",
                            f"{pct(rate(teacher, 'pedestrian_collision')[0])}\\%")
            cell.append(pct(rate(data.eps('vlmnav_rule', setup, track, seeds))[0]) + " $\\rightarrow$ " + pct(rate(rule)[0]))
            cell.append(pct(rate(teacher)[0]) if teacher else "--")
            for lab, _ in STUDENTS:  # (the non-privileged policies; goal track)
                se = data.eps(lab, setup, track, seeds) if track == "goal" else []
                cell.append(pct(rate(se)[0]) if se else "--")
            rows.append(f"{setup.capitalize()} & {track} & " + " & ".join(cell) + " \\\\")
            q = paired(data.eps("vlmnav_rule", setup, track, seeds), rule)
            ci_cell.append(f"{signed(q['diff'])} \\scriptsize[{signed(q['lo'])}, {signed(q['hi'])}]\\normalsize")
            r_t = rate(teacher) if teacher else None
            ci_cell.append(f"{pct(r_t[0])} \\scriptsize[{pct(r_t[1])}, {pct(r_t[2])}]\\normalsize" if r_t else "--")
            for lab, _ in STUDENTS:
                r_s = rate(data.eps(lab, setup, track, seeds)) if track == "goal" and data.eps(lab, setup, track, seeds) else None
                ci_cell.append(f"{pct(r_s[0])} \\scriptsize[{pct(r_s[1])}, {pct(r_s[2])}]\\normalsize" if r_s else "--")
            ci_rows.append(f"{setup.capitalize()} & {track} & " + " & ".join(ci_cell) + " \\\\")
    w.table("test.tex", rows)
    w.table("test_ci.tex", ci_rows)
    return {"lifts": lifts, "rule_gaps": rule_gaps}


STUDENTS = (("rl_lidar_student", "Lidar"), ("rl_camera_student", "Depth"))
"""The non-privileged policies (the released students, distilled from the privileged policy for the G1's MID-360 lidar
and D435i depth camera; logs/bench_students) and their macro tags."""


def camref_part(w):
    """Section 5.5 and supplement (plans/plan_planners_camera.md, exploratory): the dynamic-window planner and ORCA with
    the onboard camera tracker instead of ideal tracks (goal track, test seeds 1-3), against their ideal-track runs and
    against the models with the same tracker (model minus planner, McNemar, Holm over the four pairs)."""
    data = Data(["bench_camref", "bench_test", "bench_e3"])
    seeds, setups = {1, 2, 3}, ("sidewalk", "crossing")
    planners = (("Dwa", "dwa-route_full"), ("Orca", "orca_full"))
    models = (("Qwen", "qwen3.5-27b-vlmnav_full-camera"), ("Gemma", "gemma-4-31b-vlmnav_full-camera"))
    if any(len(data.eps(f"{lab}-camera", s_, "goal", seeds)) < 96 for _, lab in planners for s_ in setups):
        return
    for tag, lab in planners:
        eps = sum((data.eps(f"{lab}-camera", s_, "goal", seeds) for s_ in setups), [])
        r = rate(eps)
        w.macro(f"camRef{tag}Succ", f"{pct(r[0])}\\%")
        w.macro(f"camRef{tag}SuccCI", f"[{pct(r[1])}, {pct(r[2])}]")
        for cond, ctag in ((lab, "Ideal"), (f"{lab}-camera", "Camera")):  # (who closed the gap in the contacts)
            contacts = [e["contact"] for s_ in setups for e in data.eps(cond, s_, "goal", seeds)
                        if e["outcome"] == "pedestrian_collision" and "contact" in e]
            k = sum(c["robot_approach"] > c["ped_approach"] for c in contacts)
            if contacts:
                lo, hi = wilson(k, len(contacts))
                w.macro(f"camRef{tag}Closed{ctag}", f"{pct(k / len(contacts))}\\%")
                w.macro(f"camRef{tag}Closed{ctag}CI", f"[{pct(lo)}, {pct(hi)}]")
                w.macro(f"camRef{tag}Contacts{ctag}", str(len(contacts)))
        for o, ot in (("goal_reached", "Succ"), ("pedestrian_collision", "Ped")):
            d = pooled_paired(data, lab, f"{lab}-camera", o, track="goal", seeds=seeds)  # (camera minus ideal tracks)
            w.macro(f"camRef{tag}{ot}Diff", signed(d["diff"]))
            w.macro(f"camRef{tag}{ot}DiffCI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
            w.macro(f"camRef{tag}{ot}DiffP", p_expr(d["p"]))
    res = [(mt, pt, pooled_paired(data, f"{pl}-camera", ml, track="goal", seeds=seeds))  # (model minus planner)
           for mt, ml in models for pt, pl in planners]
    below = above = 0
    for (mt, pt, d), ph in zip(res, holm([d["p"] for _, _, d in res])):
        w.macro(f"camRef{mt}Vs{pt}", signed(d["diff"]))
        w.macro(f"camRef{mt}Vs{pt}CI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
        w.macro(f"camRef{mt}Vs{pt}PHolm", p_expr(ph, "Holm"))
        below += d["diff"] < 0 and ph < 0.05
        above += d["diff"] > 0 and ph < 0.05
    w.macro("camRefPhrase", "both models succeed significantly less often than either planner" if below == len(res) else
            "neither model's success differs significantly from either planner's" if below == above == 0 else
            f"the models succeed significantly less often in {words(below)} and more often in {words(above)} of the "
            f"{words(len(res))} model--planner pairs")
    print("[camref] planners with the camera tracker: " + ", ".join(
        f"{mt}-{pt} {100 * d['diff']:+.1f}" for mt, pt, d in res), flush=True)


def camref_rep_part(w):
    """Supplement (plans/plan_planners_camera_rep.md): on seeds 4-6, the models with the camera tracker against the planners
    with it (model minus planner, McNemar, Holm over the four pairs), and the planner with the camera tracker against its
    ideal-track run on the same seeds (logs/bench_seeds)."""
    data = Data(["bench_rep", "bench_seeds"])
    seeds, setups = {4, 5, 6}, ("sidewalk", "crossing")
    planners = (("Dwa", "dwa-route_full"), ("Orca", "orca_full"))
    models = (("Qwen", "qwen3.5-27b-vlmnav_full-camera"), ("Gemma", "gemma-4-31b-vlmnav_full-camera"))
    labels = [f"{lab}-camera" for _, lab in planners] + [lab for _, lab in models]
    if any(len(data.eps(lab, s_, "goal", seeds)) < 96 for lab in labels for s_ in setups):
        return
    for tag, lab in planners:
        r = rate(sum((data.eps(f"{lab}-camera", s_, "goal", seeds) for s_ in setups), []))
        w.macro(f"camRefRep{tag}Succ", f"{pct(r[0])}\\%")
        w.macro(f"camRefRep{tag}SuccCI", f"[{pct(r[1])}, {pct(r[2])}]")
    d = pooled_paired(data, "dwa-route_full", "dwa-route_full-camera", track="goal", seeds=seeds)
    if d and d["n"] == 192:
        w.macro("camRefRepDwaSuccDiff", signed(d["diff"]))
        w.macro("camRefRepDwaSuccDiffCI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
        w.macro("camRefRepDwaSuccDiffP", p_expr(d["p"]))
    res = [(mt, pt, pooled_paired(data, f"{pl}-camera", ml, track="goal", seeds=seeds))  # (model minus planner)
           for mt, ml in models for pt, pl in planners]
    below = above = 0
    for (mt, pt, d), ph in zip(res, holm([d["p"] for _, _, d in res])):
        w.macro(f"camRefRep{mt}Vs{pt}", signed(d["diff"]))
        w.macro(f"camRefRep{mt}Vs{pt}CI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
        w.macro(f"camRefRep{mt}Vs{pt}PHolm", p_expr(ph, "Holm"))
        below += d["diff"] < 0 and ph < 0.05
        above += d["diff"] > 0 and ph < 0.05
    w.macro("camRefRepPhrase", "both models succeed significantly less often than either planner" if below == len(res) else
            "neither model's success differs significantly from either planner's" if below == above == 0 else
            f"the models succeed significantly less often in {words(below)} and more often in {words(above)} of the "
            f"{words(len(res))} model--planner pairs")
    print("[camref rep] seeds 4-6: " + ", ".join(f"{mt}-{pt} {100 * d['diff']:+.1f}" for mt, pt, d in res), flush=True)


def students_rep_part(w):
    """Section 5.5 and supplement (plans/plan_students_camera_rep.md, pre-specified): on seeds 4-6, the lidar and depth
    students against Qwen3.5-27B and Gemma 4 with the interface and the onboard camera tracker; success, student minus
    model, McNemar with Holm over the four pairs (primary), pedestrian contact the same (secondary)."""
    data = Data(["bench_rep"])
    seeds, setups = {4, 5, 6}, ("sidewalk", "crossing")
    models = (("Qwen", "qwen3.5-27b-vlmnav_full-camera"), ("Gemma", "gemma-4-31b-vlmnav_full-camera"))
    labels = [lab for lab, _ in STUDENTS] + [lab for _, lab in models]
    if any(len(data.eps(lab, s_, "goal", seeds)) < 96 for lab in labels for s_ in setups):
        return
    for s_ in setups:  # (the paired episodes' initial conditions agree across the four controllers)
        ref = {(e["seed"], e["env"]): e for e in data.eps(labels[0], s_, "goal", seeds)}
        for lab in labels[1:]:
            for e in data.eps(lab, s_, "goal", seeds):
                r = ref[(e["seed"], e["env"])]
                assert all(r[k] == e[k] for k in ("kind", "level", "start_dist")), f"{lab}: initial conditions differ"
    for lab, tag in [(lab, tag) for lab, tag in STUDENTS] + [(lab, tag) for tag, lab in models]:
        eps = sum((data.eps(lab, s_, "goal", seeds) for s_ in setups), [])
        r = rate(eps)
        w.macro(f"repCam{tag}Succ", f"{pct(r[0])}\\%")
        w.macro(f"repCam{tag}SuccCI", f"[{pct(r[1])}, {pct(r[2])}]")
    for o, ot in (("goal_reached", ""), ("pedestrian_collision", "Ped")):
        res = [(st, mt, pooled_paired(data, ml, sl, o, track="goal", seeds=seeds))  # (student minus model)
               for sl, st in STUDENTS for mt, ml in models]
        for (st, mt, d), ph in zip(res, holm([d["p"] for _, _, d in res])):
            w.macro(f"repCam{st}Vs{mt}{ot}", signed(d["diff"]))
            w.macro(f"repCam{st}Vs{mt}{ot}CI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
            w.macro(f"repCam{st}Vs{mt}{ot}PHolm", p_expr(ph, "Holm"))
            d["holm"] = ph
        if o == "goal_reached":
            above = sum(d["diff"] > 0 and d["holm"] < 0.05 for _, _, d in res)
            below = sum(d["diff"] < 0 and d["holm"] < 0.05 for _, _, d in res)
            w.macro("repCamAbove", words(above))
            w.macro("repCamPairs", words(len(res)))
            w.macro("repCamPhrase", "both students succeed significantly more often than both models" if above == len(res)
                    else "no student--model difference in success is significant" if above == below == 0 else
                    f"the students succeed significantly more often in {words(above)} and less often in {words(below)} "
                    f"of the {words(len(res))} student--model pairs")
            print(f"[students rep] seeds 4-6: students above the camera-tracker models in {above} of {len(res)} pairs "
                  f"(Holm): " + ", ".join(f"{st}-{mt} {100 * d['diff']:+.1f}" for st, mt, d in res), flush=True)


def students_part(w):
    """Sections 5.3 and 5.5 and supplement (plans/plan_students.md): the non-privileged policies on the goal track of the
    test seeds, against the privileged policy (paired; Holm over the students, pooled over setups, and over the four
    setup cells) and, exploratory, the models with the interface and with the onboard camera tracker against them."""
    data = Data(["bench", "bench_test", "bench_e3", "bench_students"])
    seeds, setups = {1, 2, 3}, ("sidewalk", "crossing")
    if any(len(data.eps(lab, s_, "goal", seeds)) < 96 for lab, _ in STUDENTS for s_ in setups):
        return
    # identity: the teacher in each student's world plays its game-view episodes
    keys = ("outcome", "time", "path_len", "min_ped_gap")
    for world, tag in (("rl_teacher_lidarworld", "Lidar"), ("rl_teacher_cameraworld", "Depth")):
        same = total = 0
        for s_ in setups:
            ref = {(e["seed"], e["env"]): e for e in data.eps("rl_teacher", s_, "goal", seeds)}
            for e in data.eps(world, s_, "goal", seeds):
                r = ref.get((e["seed"], e["env"]))
                total += 1
                same += r is not None and all(r[k] == e[k] for k in keys)
        w.macro(f"studentWorld{tag}Same", f"{same} of {total}")
        print(f"[students] teacher in the {tag.lower()} student's world: {same} of {total} episodes identical")
    gaps, cell_ps = {}, {}
    for lab, tag in STUDENTS:
        eps = sum((data.eps(lab, s_, "goal", seeds) for s_ in setups), [])
        r, q = rate(eps), rate(eps, "pedestrian_collision")
        w.macro(f"student{tag}Succ", f"{pct(r[0])}\\%")
        w.macro(f"student{tag}SuccCI", f"[{pct(r[1])}, {pct(r[2])}]")
        w.macro(f"student{tag}Ped", f"{pct(q[0])}\\%")
        w.macro(f"student{tag}PedCI", f"[{pct(q[1])}, {pct(q[2])}]")
        for s_ in setups:
            rs = rate(data.eps(lab, s_, "goal", seeds))
            w.macro(f"student{tag}Succ{s_.capitalize()}", f"{pct(rs[0])}\\%")
            w.macro(f"student{tag}Succ{s_.capitalize()}CI", f"[{pct(rs[1])}, {pct(rs[2])}]")
        for o, ot in (("goal_reached", ""), ("pedestrian_collision", "Ped")):
            d = pooled_paired(data, lab, "rl_teacher", o, track="goal", seeds=seeds)  # (the teacher minus the student)
            w.macro(f"studentGap{tag}{ot}", signed(d["diff"]))
            w.macro(f"studentGap{tag}{ot}CI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
            if o == "goal_reached":
                gaps[tag] = d["p"]
            else:
                w.macro(f"studentGap{tag}PedP", p_expr(d["p"]))
            if o == "goal_reached":
                for s_ in setups:
                    c = paired(data.eps(lab, s_, "goal", seeds), data.eps("rl_teacher", s_, "goal", seeds))
                    w.macro(f"studentGap{tag}{s_.capitalize()}", signed(c["diff"]))
                    w.macro(f"studentGap{tag}{s_.capitalize()}CI", f"[{signed(c['lo'])}, {signed(c['hi'])}]")
                    cell_ps[f"studentGap{tag}{s_.capitalize()}"] = c["p"]
        for m, short in zip(MODELS, ("Qwen", "Gemma")):  # (exploratory: the models against the student, unadjusted)
            for other, otag in ((f"{m}_{FULL}", ""), (f"{m}_full-camera", "Cam")):
                d = pooled_paired(data, lab, other, track="goal", seeds=seeds)
                if d is None or d["n"] < 150:
                    continue
                w.macro(f"student{tag}Vs{short}{otag}", signed(d["diff"]))
                w.macro(f"student{tag}Vs{short}{otag}CI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
                w.macro(f"student{tag}Vs{short}{otag}P", p_expr(d["p"]))
    for (tag, p_), p_adj in zip(gaps.items(), holm(list(gaps.values()))):
        w.macro(f"studentGap{tag}PHolm", p_expr(p_adj, "Holm"))
    for (k, p_), p_adj in zip(cell_ps.items(), holm(list(cell_ps.values()))):
        w.macro(f"{k}PHolm", p_expr(p_adj, "Holm"))
    # supplement table: success per setup and both (Wilson), each student's gap to the privileged policy (paired)
    rows = []
    for name, sel in (("Sidewalk", ("sidewalk",)), ("Crossing", ("crossing",)), ("Both", setups)):
        t_eps = sum((data.eps("rl_teacher", s_, "goal", seeds) for s_ in sel), [])
        r_t = rate(t_eps)
        cells = [f"{pct(r_t[0])} \\scriptsize[{pct(r_t[1])}, {pct(r_t[2])}]\\normalsize"]
        for lab, tag in STUDENTS:
            r_s = rate(sum((data.eps(lab, s_, "goal", seeds) for s_ in sel), []))
            if len(sel) == 1:
                c = paired(data.eps(lab, sel[0], "goal", seeds), data.eps("rl_teacher", sel[0], "goal", seeds))
            else:
                c = pooled_paired(data, lab, "rl_teacher", track="goal", seeds=seeds)
            cells.append(f"{pct(r_s[0])} \\scriptsize[{pct(r_s[1])}, {pct(r_s[2])}]\\normalsize")
            cells.append(f"{signed(c['diff'])} \\scriptsize[{signed(c['lo'])}, {signed(c['hi'])}]\\normalsize")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    w.table("students.tex", rows)
    teacher = sum((data.eps("rl_teacher", s_, "goal", seeds) for s_ in setups), [])
    r, q = rate(teacher), rate(teacher, "pedestrian_collision")
    w.macro("teacherGoalSucc", f"{pct(r[0])}\\%")
    w.macro("teacherGoalSuccCI", f"[{pct(r[1])}, {pct(r[2])}]")
    w.macro("teacherGoalPed", f"{pct(q[0])}\\%")
    print("[students] success (pooled):", {tag: round(100 * rate(sum((data.eps(lab, s_, "goal", seeds) for s_ in setups),
                                                                  []))[0], 1) for lab, tag in STUDENTS},
          "teacher", round(100 * r[0], 1))


E2_KEYS = {"qwen3.5-9b-vlmnav": "QwenSmall", "qwen3.5-27b-vlmnav": "QwenMid", "qwen3.5-122b-vlmnav": "QwenLarge",
           "qwen3.8-27b-vlmnav": "QwenNew", "qwen3.8-flash-vlmnav": "QwenFlash", "gemma-4-31b-vlmnav": "Gemma",
           "mimo-embodied-7b-vlmnav": "Mimo", "embodied-r1.5-vlmnav": "EmbodiedRone", "unifolm-er-1-vlmnav": "Unifolm",
           "hy-embodied-vlmnav": "HyEmbodied"}
"""Macro names of the E2 models (no digits in LaTeX macro names)."""
E2_MODELS = {"qwen3.5-9b-vlmnav": "Qwen3.5-9B", "qwen3.5-27b-vlmnav": "Qwen3.5-27B", "qwen3.5-122b-vlmnav":
             "Qwen3.5-122B-A10B", "qwen3.8-27b-vlmnav": "Qwen3.8-27B", "qwen3.8-flash-vlmnav": "Qwen3.8-Flash-Next",
             "gemma-4-31b-vlmnav": "Gemma~4 31B", "mimo-embodied-7b-vlmnav": "MiMo-Embodied-7B",
             "embodied-r1.5-vlmnav": "Embodied-R1.5-8B", "unifolm-er-1-vlmnav": "UnifoLM-ER-1-4B",
             "hy-embodied-vlmnav": "Hy-Embodied-VLM-1.0"}


def models_part(w):
    """Section 5.3: every model plain (main grid) and with the interface (test runs; logs/bench_e2 for the others)."""
    data = Data(["bench", "bench_test", "bench_e2", "bench_fact"])
    seeds, entries, lifts = {1, 2, 3}, [], {}
    for m, name in E2_MODELS.items():
        full_label = f"{m}_{FULL}" if m in MODELS else f"{m}_full"
        e = {"name": name}
        ok = True
        for setup in ("sidewalk", "crossing"):
            plain = sum((data.eps(plain_label(data, m, setup, t, seeds), setup, t, seeds) for t in ("goal", "language")),
                        [])
            full = sum((data.eps(full_label, setup, t, seeds) for t in ("goal", "language")), [])
            if len(full) < 150:
                ok = False
                break
            e[setup] = {"plain": rate(plain), "full": rate(full)}
            lifts[(m, setup)] = paired(plain, full)
        if ok:
            entries.append(e)
    rule = {"name": "Fixed rule", "rule": True}
    for setup in ("sidewalk", "crossing"):
        plain = sum((data.eps("vlmnav_rule", setup, t, seeds) for t in ("goal", "language")), [])
        full = sum((data.eps("vlmnav-rule_full", setup, t, seeds) for t in ("goal", "language")), [])
        rule[setup] = {"plain": rate(plain), "full": rate(full)}
    teacher = {s: rate(data.eps("rl_teacher", s, "goal", seeds))[0] for s in ("sidewalk", "crossing")}
    entries.sort(key=lambda e: -(e["sidewalk"]["plain"][0] + e["crossing"]["plain"][0]))  # (best plain model on top)
    if entries:
        models_figure(w, entries + [rule], teacher=teacher)
        w.macro("numModelsWithInterface", words(len(entries)))
    # per model and cell (supplement): plain -> full success, and the lift pooled over cells (paired episodes)
    rows, pooled, ps, main_diffs, n_same, glmm = [], [], [], [], 0, []
    for m, name in E2_MODELS.items():
        full_label = f"{m}_{FULL}" if m in MODELS else f"{m}_full"
        cells, d_all, a_all, b_all, d_main, grows, scenes = [], [], [], [], [], [], []
        for setup in ("sidewalk", "crossing"):
            for track in ("goal", "language"):
                label = plain_label(data, m, setup, track, seeds)
                n_same += label != m
                plain, full = data.eps(label, setup, track, seeds), data.eps(full_label, setup, track, seeds)
                if label != m:  # (the check: the same lift against the main evaluation's plain run)
                    im = {(e["seed"], e["env"]): e for e in data.eps(m, setup, track, seeds)}
                    ifl = {(e["seed"], e["env"]): e for e in full}
                    d_main += [float(ifl[k]["outcome"] == "goal_reached") - float(im[k]["outcome"] == "goal_reached")
                               for k in sorted(set(im) & set(ifl))]
                if not full:
                    cells.append("--")
                    continue
                cells.append(f"{pct(rate(plain)[0])} $\\rightarrow$ {pct(rate(full)[0])}")
                ia, ib = {(e["seed"], e["env"]): e for e in plain}, {(e["seed"], e["env"]): e for e in full}
                for k in sorted(set(ia) & set(ib)):
                    a_all.append(ia[k]["outcome"] == "goal_reached")
                    b_all.append(ib[k]["outcome"] == "goal_reached")
                    d_all.append(float(b_all[-1]) - float(a_all[-1]))
                    scenes.append((setup,) + k)
                    for bit, e in ((0, ia[k]), (1, ib[k])):  # (rows of the planned mixed model)
                        grows.append({"bits": (bit,), "outcome": e["outcome"], "setup": setup, "track": track,
                                      "scenario": (setup, track) + k})
        if not d_all:
            continue
        d = np.array(d_all)
        lo, hi = cluster_bootstrap(d, scenes)  # (the goal and language tracks share each scene)
        ps.append(cluster_perm_p(d, scenes))  # (scene-level permutation test on the pooled pairs; Holm over models)
        pooled.append((name, cells, d.mean(), lo, hi, len(d), float(np.mean(a_all)), float(np.mean(b_all))))
        if d_main:
            main_diffs.append(abs(np.mean(d_main) - d.mean()))
        g = glmm_effects(grows, outcomes=("goal_reached",), names=("interface",), covariates=("setup", "track"))
        if g.get("goal_reached"):  # (the analysis plan's pooled mixed model for the lift: random intercept per episode)
            glmm.append((g["goal_reached"][0], d.mean()))
        w.macro(f"numLift{E2_KEYS[m]}", signed(d.mean()))
        w.macro(f"numLift{E2_KEYS[m]}CI", f"[{signed(lo)}, {signed(hi)}]")
        w.macro(f"numPlain{E2_KEYS[m]}", f"{pct(np.mean(a_all))}\\%")
        w.macro(f"numFull{E2_KEYS[m]}", f"{pct(np.mean(b_all))}\\%")
    for (name, cells, mean, lo, hi, n, _, _), p_adj in zip(pooled, holm(ps) if ps else []):
        rows.append(f"{name} & " + " & ".join(cells) + f" & {signed(mean)} [{signed(lo)}, {signed(hi)}] & "
                    f"{fmt_p(p_adj)} \\\\")
    w.table("models.tex", rows)
    w.macro("numModelsSameServerCells", str(n_same))
    if glmm:
        w.macro("numGlmmLiftMaxDiff", f"{max(math.ceil(1000 * max(abs(r['effect'] - dm) for r, dm in glmm)) / 10, 0.1):.1f}")
        g_holm = holm([r["p"] for r, _ in glmm])
        agree = sum((gp < 0.05) == (mp < 0.05) for gp, mp in zip(g_holm, holm(ps)))
        w.macro("numGlmmLiftAgree", f"{agree} of {len(glmm)}")
    if main_diffs:
        w.macro("numLiftServerMaxDiff", pct(max(main_diffs)))
    if pooled:
        lifted = [x for x, p_adj in zip(pooled, holm(ps)) if x[3] > 0 and p_adj < 0.05]
        w.macro("numModelsLifted", words(len(lifted)))
    # Hy-Embodied-VLM-1.0 with the full interface without steps (cvpr_jobs e2hy): the other components alone
    m, a_all, b_all, c_all, hy_scenes = "hy-embodied-vlmnav", [], [], [], []
    for setup in ("sidewalk", "crossing"):
        for track in ("goal", "language"):
            base = plain_label(data, m, setup, track, seeds)  # (the same server configuration)
            ia = {(e["seed"], e["env"]): e for e in data.eps(base, setup, track, seeds)}
            ib = {(e["seed"], e["env"]): e for e in data.eps(f"{m}_nosteps", setup, track, seeds)}
            ic = {(e["seed"], e["env"]): e for e in data.eps(f"{m}_full", setup, track, seeds)}
            for k in sorted(set(ia) & set(ib) & set(ic)):
                a_all.append(ia[k]["outcome"] == "goal_reached")
                b_all.append(ib[k]["outcome"] == "goal_reached")
                c_all.append(ic[k]["outcome"] == "goal_reached")
                hy_scenes.append((setup,) + k)
    if len(b_all) >= 300:
        a, b, c = np.array(a_all), np.array(b_all), np.array(c_all)
        for key, x, y in (("NoSteps", a, b), ("NoStepsVsFull", c, b)):  # (vs plain VLMnav; vs the full interface)
            dd = y.astype(float) - x
            lo, hi = cluster_bootstrap(dd, hy_scenes)
            p_ = cluster_perm_p(dd, hy_scenes)
            w.macro(f"numLiftHyEmbodied{key}", signed(np.mean(y) - np.mean(x)))
            w.macro(f"numLiftHyEmbodied{key}CI", f"[{signed(lo)}, {signed(hi)}]")
            w.macro(f"numLiftHyEmbodied{key}P", fmt_p(p_))
        w.macro("numFullHyEmbodiedNoSteps", f"{pct(np.mean(b))}\\%")
    if len(pooled) >= 3:  # (the plan: does the interface keep the models' ranking? and how far apart are they?)
        from scipy.stats import kendalltau

        plain_sr, full_sr = [x[6] for x in pooled], [x[7] for x in pooled]
        tau, p_tau = kendalltau(plain_sr, full_sr)
        w.macro("numModelsTau", f"{tau:.2f}")
        w.macro("numModelsTauP", p_digits(p_tau))
        w.macro("numModelsSpreadPlain", pct(max(plain_sr) - min(plain_sr)))
        w.macro("numModelsSpreadFull", pct(max(full_sr) - min(full_sr)))
        names = [x[0] for x in pooled]  # (the models at either end, plain and with the interface)
        w.macro("numModelsBestPlain", names[int(np.argmax(plain_sr))])
        w.macro("numModelsWorstPlain", names[int(np.argmin(plain_sr))])
        w.macro("numModelsBestFull", names[int(np.argmax(full_sr))])
        w.macro("numModelsWorstFull", names[int(np.argmin(full_sr))])
    return lifts


def _choices(root, seeds=(1, 2, 3)):
    """Shares of a run's decisions that are an arrow, stop (0), or a step (L, R, B), over its cells' decision logs."""
    n, c = 0, defaultdict(int)
    for setup in ("sidewalk", "crossing"):
        for track in ("goal", "language"):
            for seed in seeds:
                path = os.path.join(root, f"{setup}-{track}-s{seed}", "decisions.jsonl")
                if not os.path.exists(path):
                    continue
                for line in open(path):
                    a = (json.loads(line).get("action") or "0").split(" ")[0]
                    c["step" if a in ("L", "R", "B", "Q", "E") else "stop" if a == "0" else "arrow"] += 1
                    n += 1
    return {k: c[k] / n for k in ("arrow", "stop", "step")} if n else None


def choices_part(w):
    """Section 5.3: what each model answers, plain and with the interface (supplement table); why Hy-Embodied-VLM-1.0
    loses with the interface and MiMo-Embodied-7B hardly gains."""
    rows, full_step = [], {}
    for m, name in E2_MODELS.items():
        full_root = os.path.join(LOGS, "bench_test", f"{m}_{FULL}") if m in MODELS else \
            os.path.join(LOGS, "bench_e2", f"{m}_full")
        plain_root = next((r for r in (os.path.join(LOGS, "bench_fact", f"{m}_f000000"),
                                      os.path.join(LOGS, "bench_e2", f"{m}_plain")) if os.path.isdir(r)),
                          os.path.join(LOGS, "bench", m))  # (the plain runs on the interface's server configuration)
        plain, full = _choices(plain_root), _choices(full_root)
        if plain is None or full is None:
            continue
        full_step[m] = full["step"]
        rows.append(f"{name} & {pct(plain['arrow'])} & {pct(plain['stop'])} & {pct(full['arrow'])} & "
                    f"{pct(full['stop'])} & {pct(full['step'])} \\\\")
        key = E2_KEYS[m]
        for k in ("arrow", "stop", "step"):
            w.macro(f"choice{k.capitalize()}{key}", f"{pct(full[k])}\\%")
        w.macro(f"choiceStopPlain{key}", f"{pct(plain['stop'])}\\%")
    w.table("choices.tex", rows)
    # Hy-Embodied-VLM-1.0's steps: how often it steps when all nine arrows are drawn (clear for 0.8 m), and to which side
    n_clear = steps_clear = 0
    side = defaultdict(int)
    for path in glob.glob(os.path.join(LOGS, "bench_e2", "hy-embodied-vlmnav_full", "*-s[123]", "decisions.jsonl")):
        for line in open(path):
            d = json.loads(line)
            a, free = (d.get("action") or "0").split(" ")[0], d.get("free") or [0.0]
            if a in ("L", "R", "B"):
                side[a] += 1
            if min(free) >= 0.8:
                n_clear += 1
                steps_clear += a in ("L", "R", "B")
    if n_clear:
        w.macro("choiceHyStepAllClear", f"{pct(steps_clear / n_clear)}\\%")
        for k, name in (("L", "Left"), ("R", "Right"), ("B", "Back")):
            w.macro(f"choiceHyStep{name}", f"{pct(side[k] / sum(side.values()))}\\%")
    if "hy-embodied-vlmnav" in full_step and len(full_step) > 1:
        top = max((m for m in full_step if m != "hy-embodied-vlmnav"), key=full_step.get)
        w.macro("choiceStepMaxOthers", f"{pct(full_step[top])}\\%")
        w.macro("choiceStepMaxOthersName", E2_MODELS[top])


OKABE = {"goal_reached": "#0072B2", "pedestrian_collision": "#D55E00", "obstacle_collision": "#7F6A3B",
         "roadway": "#CC79A7", "time_out": "#7F7F7F"}
OUT_NAMES = {"goal_reached": "Success", "pedestrian_collision": "Pedestrian Contact", "obstacle_collision":
             "Structure Contact", "roadway": "Roadway Entry", "time_out": "Timeout"}
FACTOR_NAMES = {"prompt": "Avoidance prompt", "rate": "0.5 s period", "anticipation": "Anticipation",
                "clearance": "Clearance", "map": "Roadway map", "moves": "Recovery steps"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "serif", "pdf.fonttype": 42})
    return plt


def factorial_figure(w, eff, rows=None):
    """Forest plot: each component's main effect (points, 95% CI) on every outcome, both models pooled, with each
    model's own estimate as a small marker (diamond: Qwen3.5-27B above; triangle: Gemma 4 below)."""
    plt = _plt()
    from matplotlib.lines import Line2D
    per = {}
    if rows:
        per = {m: effects([r for r in rows if r["model"] == m]) for m in MODELS}
    fig, axes = plt.subplots(1, len(OUT_KEYS), figsize=(6.9, 1.98), sharey=True, constrained_layout=True)
    ys = np.arange(len(FACTORS))[::-1]
    for ax, o in zip(axes, OUT_KEYS):
        res = {r["factor"]: r for r in eff[o]}
        for y, f in zip(ys, FACTORS):
            r = res[f]
            sig = r["p_holm"] < 0.05
            ax.plot([100 * r["lo"], 100 * r["hi"]], [y, y], color=OKABE[o], lw=1.3, solid_capstyle="round")
            ax.plot(100 * r["effect"], y, "o", ms=3.3, color=OKABE[o] if sig else "white", mec=OKABE[o], mew=1.0)
            for (m, e_m), (dy, mk) in zip(per.items(), ((0.27, "D"), (-0.27, "^"))):
                q = next(x for x in e_m[o] if x["factor"] == f)
                ax.plot(100 * q["effect"], y + dy, mk, ms=2.6, color="#555555", mew=0, alpha=0.85)
        ax.axvline(0, color="#888888", lw=0.6, zorder=0)
        ax.set_title(OUT_NAMES[o], color=OKABE[o], fontweight="medium", pad=4)
        ax.grid(axis="x", color="#EAEAEA", lw=0.5)
    axes[0].set_yticks(ys, [FACTOR_NAMES[f] for f in FACTORS])
    fig.supxlabel("Main Effect (percentage points)", fontsize=7)
    handles = [Line2D([], [], marker="o", ls="", ms=3.3, color="#333333", label="Holm p < 0.05"),
               Line2D([], [], marker="o", ls="", ms=3.3, mfc="white", mec="#333333", mew=1.0, label="Not significant"),
               Line2D([], [], marker="D", ls="", ms=2.8, color="#555555", label="Qwen3.5-27B"),
               Line2D([], [], marker="^", ls="", ms=2.8, color="#555555", label="Gemma 4 31B")]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, fontsize=6, frameon=False,
               handletextpad=0.3, columnspacing=1.2)
    fig.savefig(os.path.join(w.out, "figures", "factorial.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def configs_figure(w, rows):
    """Outcome shares of the 16 factorial configurations (both models and setups pooled), sorted by success, with the
    design matrix (filled: component on)."""
    plt = _plt()
    by = defaultdict(list)
    for r in rows:
        by[r["bits"]].append(r["outcome"])
    configs = sorted(by, key=lambda b: np.mean([o == "goal_reached" for o in by[b]]))
    fig, (axm, axb) = plt.subplots(1, 2, figsize=(3.35, 2.6), gridspec_kw={"width_ratios": [1.1, 3]}, sharey=True,
                                   constrained_layout=True)
    for y, bits in enumerate(configs):
        for x, on in enumerate(bits):
            axm.plot(x, y, "o", ms=4.0 if on else 2.2, color="#222222" if on else "#C8C8C8", mew=0)
        left = 0.0
        outs = by[bits]
        for o in OUT_KEYS:
            share = np.mean([x == o for x in outs])
            axb.barh(y, 100 * share, left=100 * left, color=OKABE[o], height=0.72, edgecolor="white", linewidth=0.4)
            left += share
    axm.set_xticks(range(6), ["P", "R", "A", "C", "M", "S"])
    axm.set_xlim(-0.6, 5.6)
    axm.set_yticks([])
    axm.spines["left"].set_visible(False)
    axb.set_xlim(0, 100)
    axb.set_xlabel("share of episodes (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=OKABE[o]) for o in OUT_KEYS]
    axb.legend(handles, [OUT_NAMES[o] for o in OUT_KEYS], fontsize=5.5, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.0, columnspacing=0.8)
    fig.savefig(os.path.join(w.out, "figures", "configs.pdf"))
    plt.close(fig)


def _draw_topdown(ax, plt, legend_inside=False):
    """The clear distances of Eqs. 1-2 seen from above, for a constructed scene (a building front, the roadway, one
    person crossing), with the people term computed by the controller's own code; returns the conflict time shown."""
    import math as _math
    from types import SimpleNamespace

    from g1_patrol.bench.controllers import VLMNav

    wall, curb, r_p = 1.3, -1.75, 0.25  # building front and curb (m left of the robot), person radius
    person = (2.2, -1.2, -0.4, 1.1)  # m forward, m left, m/s forward, m/s left
    ang = [_math.radians(a) for a in range(-40, 41, 10)]

    def disc(a, w_, cx, cy, r):  # distance along a until a corridor of half width w_ touches the disc
        e, p = np.array([_math.cos(a), _math.sin(a)]), np.array([cx, cy])
        s_, perp = float(p @ e), abs(e[0] * p[1] - e[1] * p[0])
        return _math.inf if s_ <= 0 or perp >= w_ + r else s_ - _math.sqrt((w_ + r) ** 2 - perp ** 2)

    def front(a, w_):
        return (wall - w_ * _math.cos(a)) / _math.sin(a) if a > 0 else _math.inf

    f0, l0, vf, vl = person
    now = [min(front(a, 0.28), disc(a, 0.28, f0, l0, r_p)) - 0.2 for a in ang]  # VLMnav: the depth image now
    base = [min(min(front(a, 0.40), disc(a, 0.40, f0, l0, r_p)) - 0.2,
                max(curb / _math.sin(a) - 0.3, 0) if a < 0 else _math.inf, 5.0) for a in ang]
    ctl = SimpleNamespace(angles=ang, plan_s=0.5, max_speed=0.8, motion_arrows=2.0, anticipation_gap=0.6)
    pai = VLMNav.motion_free(ctl, base, [person])
    X = lambda left: left  # noqa: E731  (plot x mirrored, so that the building is on the right as in the episode)
    ax.axvspan(X(wall), X(wall) + 1, color="#D9D2C3", lw=0)
    ax.text(X(wall) + 0.22, 1.5, "building (depth, lidar)", ha="center", va="center", rotation=90, fontsize=5.5,
            color="#5A4F3A")
    ax.axvspan(X(curb) - 1, X(curb), color="#CFCFCF", lw=0)
    ax.text(X(curb) - 0.22, 1.5, "roadway (map)", ha="center", va="center", rotation=90, fontsize=5.5, color="#555555")
    for a, d in zip(ang, now):
        d = min(d, 3.0)
        ax.plot([0, X(d * _math.sin(a))], [0, d * _math.cos(a)], color="#9A9A9A", lw=0.8, ls=(0, (2, 1.5)), zorder=2)
    for a, d in zip(ang, pai):
        if d >= 0.8:
            L = min(d, 3.0)
            ax.annotate("", xy=(X(L * _math.sin(a)), L * _math.cos(a)), xytext=(0, 0), zorder=3,
                        arrowprops=dict(arrowstyle="-|>", color="#0072B2", lw=1.0, mutation_scale=7))
    ts = np.arange(0, 2.01, 0.5)
    px, py = X(l0 + vl * ts), f0 + vf * ts
    ax.plot(px, py, color="#D55E00", lw=0.8, ls=":", zorder=4)
    for t, x, y in zip(ts, px, py):
        ax.plot(x, y, "o", ms=6 if t == 0 else 3, color="#D55E00", alpha=1.0 if t == 0 else 0.55, zorder=5, mew=0)
        if t in (1.0, 2.0):  # (on white, as the arrows pass behind)
            ax.text(x, y + 0.1, f"{t:.0f} s", fontsize=5.5, color="#D55E00", ha="center", va="bottom", zorder=7,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.9))
    ax.annotate("", xy=(X(l0 + vl * 0.6), f0 + vf * 0.6), xytext=(X(l0), f0), zorder=5,
                arrowprops=dict(arrowstyle="-|>", color="#D55E00", lw=1.0, mutation_scale=6))
    k = min((i for i in range(9) if 0 < pai[i] < base[i] - 0.05), key=lambda i: abs(ang[i]))  # (straight ahead)
    a = ang[k]
    v = min(0.8, (base[k] - 0.3) / 0.5)
    tt = np.arange(0.1, 2.0001, 0.1)
    rob = np.stack([v * tt * _math.cos(a), v * tt * _math.sin(a)], 1)
    per = np.stack([f0 + vf * tt, l0 + vl * tt], 1)
    j = int(np.argmax(np.linalg.norm(rob - per, axis=1) < 0.6))
    ax.add_patch(plt.Circle((X(per[j, 1]), per[j, 0]), 0.6, fill=False, ls="--", lw=0.6, color="#D55E00", zorder=4))
    for t in (0.5, 1.0, 1.5):
        if t < tt[j] - 1e-6:
            ax.plot(X(v * t * _math.sin(a)), v * t * _math.cos(a), "o", ms=2.5, color="#0072B2", mew=0, zorder=6)
    ax.plot(X(rob[j, 1]), rob[j, 0], "x", ms=5, color="#0072B2", mew=1.2, zorder=6)
    ax.plot(X(per[j, 1]), per[j, 0], "o", ms=3, color="#D55E00", zorder=6, mew=0)
    ax.text(X(rob[j, 1]) - 0.12, rob[j, 0] - 0.02, f"$t^\\ast$ = {tt[j]:.1f} s", fontsize=6, ha="right", va="center",
            color="#0072B2", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), zorder=7)
    ax.add_patch(plt.Circle((0, 0), 0.18, color="#333333", zorder=6))
    short = legend_inside
    ax.plot([], [], color="#9A9A9A", lw=0.8, ls=(0, (2, 1.5)), label="VLMnav (now)" if short else "clear now (VLMnav)")
    ax.plot([], [], color="#0072B2", lw=1.2, label="PAI (next 2 s)" if short else "clear for the next 2 s (PAI)")
    ax.plot([], [], "o", color="#D55E00", ms=4, label="person, forecast" if short else "tracked person, 2 s forecast")
    if legend_inside:  # (beside the scene, for the teaser's narrow panel)
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), ncol=1, fontsize=5.5, frameon=False, handlelength=1.5,
                  borderpad=0.1, labelspacing=0.5, borderaxespad=0.2)
        ax.set_ylim(-0.3, 3.3)
        ax.set_anchor("W")
    else:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.5, frameon=False,
                  handlelength=1.6, columnspacing=1.0)
        ax.set_ylim(-0.35, 3.3)
    ax.set_xlim(X(curb) - 0.45, X(wall) + 0.45)
    ax.set_aspect("equal")
    ax.axis("off")
    return tt[j]


def models_figure(w, entries, rule=None, teacher=None):
    """Plain VLMnav (open) and with the interface (filled) per model and setup, tracks pooled; 95% Wilson intervals."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.5), sharey=True, constrained_layout=True)
    names = [e["name"].replace("~", " ") for e in entries]  # (LaTeX ties in the names)
    ys = np.arange(len(entries))[::-1]
    for ax, setup in zip(axes, ("sidewalk", "crossing")):
        for y, e in zip(ys, entries):
            b, f = e[setup]["plain"], e[setup]["full"]
            color = "#555555" if e.get("rule") else "#0072B2"
            ax.plot([100 * b[0], 100 * f[0]], [y, y], color=color, lw=0.8, alpha=0.7)
            ax.plot(100 * b[0], y, "o", ms=3, mfc="white", mec=color, mew=0.9)
            ax.plot(100 * f[0], y, "o", ms=3.4, color=color)
            ax.plot([100 * f[1], 100 * f[2]], [y, y], color=color, lw=1.6, alpha=0.35, solid_capstyle="round")
        if teacher and teacher.get(setup) is not None:
            ax.axvline(100 * teacher[setup], color="#D55E00", lw=0.8, ls="--")
        ax.set_title(setup.capitalize())
        ax.set_xlabel("success (%)")
        ax.set_xlim(0, 100)
        ax.grid(axis="x", color="#E5E5E5", lw=0.5)
    axes[0].set_yticks(ys, names)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec="#0072B2", ms=3.5, label="VLMnav"),
               Line2D([], [], marker="o", ls="", color="#0072B2", ms=3.5, label="with interface"),
               Line2D([], [], color="#D55E00", ls="--", lw=0.8, label="RL policy (goal track)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, fontsize=5.5, frameon=False, handletextpad=0.3,
               columnspacing=0.9)
    fig.savefig(os.path.join(w.out, "figures", "models.pdf"))
    plt.close(fig)


def realism_part(w):
    """Section 5.7: the same renders transferred by Cosmos3-Nano-Sim-Transfer under its depth, edge and blur controls
    (logs/bench_realism_sim/controls): which way the person walks, and how much weather prompts change the colors."""
    root = os.path.join(LOGS, "bench_realism_sim", "controls")
    if not os.path.isdir(root):
        return
    from PIL import Image

    clip = "clip_633884540_1793458461785642840"
    panels = [("render", "out_street", 0), ("depth control", "out_street", 2), ("edge control", "edge_street", 2),
              ("blur control", "blur_street", 2)]
    plt = _plt()
    fig, axes = plt.subplots(2, 4, figsize=(3.35, 1.55), gridspec_kw={"height_ratios": [1, 1.25]})
    for col, (title, d, k) in enumerate(panels):
        strip = Image.open(os.path.join(root, d, f"{clip}_strip.png")).convert("RGB")
        pw = strip.width // 3
        im = strip.crop((k * pw, 0, (k + 1) * pw, strip.height))
        axes[0, col].imshow(im)
        axes[0, col].set_title(title, fontsize=6, pad=1.5)
        axes[1, col].imshow(im.crop((int(0.22 * im.width), 0, int(0.62 * im.width), im.height)))
        for r in (0, 1):
            axes[r, col].axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01, wspace=0.03, hspace=0.04)
    fig.savefig(os.path.join(w.out, "figures", "realism.pdf"), dpi=300)
    plt.close(fig)
    import shutil

    shutil.copy(os.path.join(root, "depth_vs_edge.jpg"), os.path.join(w.out, "figures", "depth_vs_edge.jpg"))
    shift = json.load(open(os.path.join(root, "color_shift.json")))
    names = {"overcast": "Overcast", "rain": "After rain", "golden": "Golden hour", "phone": "Phone camera",
             "seed only": "Clear day, other seed"}
    trows = []
    for k in ("overcast", "rain", "golden", "phone", "seed only"):
        cells = [" & ".join(f"{v:.1f}" for v in shift[ctrl][k]) for ctrl in ("depth", "edge")]
        trows.append(f"{names[k]} & " + " & ".join(cells) + " \\\\")
    w.table("color_shift.tex", trows)
    for ctrl in ("depth", "edge"):  # (mean lightness change per prompt, and for one other seed of the same prompt)
        for k, tag in (("overcast", "Overcast"), ("rain", "Rain"), ("golden", "Golden"), ("phone", "Phone")):
            w.macro(f"numShift{ctrl.capitalize()}{tag}", f"{shift[ctrl][k][0]:.1f}")
        w.macro(f"numSeedShift{ctrl.capitalize()}", f"{shift[ctrl]['seed only'][0]:.1f}")
    # E6: does the transfer keep which way people face? (facing_check.py over the dumped render clips)
    path = os.path.join(LOGS, "bench_realism_sim", "facing", "summary.json")
    if os.path.exists(path):
        summ = json.load(open(path))
        frows = []
        for ctrl in ("depth", "edge", "blur"):
            a, t = summ[f"{ctrl}_all"], summ[f"{ctrl}_toward"]
            C = ctrl.capitalize()
            w.macro(f"facingKept{C}Toward", f"{pct(t['rate'])}\\%")
            w.macro(f"facingKept{C}TowardCI", f"[{pct(t['lo'])}, {pct(t['hi'])}]")
            w.macro(f"facingKept{C}TowardN", f"{t['kept']} of {t['n']}")
            w.macro(f"facingKept{C}All", f"{pct(a['rate'])}\\%")
            frows.append(f"{C} & {a['n'] + summ[f'{ctrl}_unmatched']} & {a['n']} & {pct(a['rate'])} [{pct(a['lo'])}, "
                         f"{pct(a['hi'])}] & {t['n']} & {pct(t['rate'])} [{pct(t['lo'])}, {pct(t['hi'])}] \\\\")
        w.table("facing.tex", frows)
        from scipy.stats import fisher_exact

        b = summ["blur_toward"]  # (blur control keeps the render's appearance: the judge's own inconsistency)
        for ctrl in ("depth", "edge"):
            t = summ[f"{ctrl}_toward"]
            p = fisher_exact([[t["kept"], t["n"] - t["kept"]], [b["kept"], b["n"] - b["kept"]]])[1]
            w.macro(f"facingFisher{ctrl.capitalize()}", p_expr(p))
        recs = json.load(open(os.path.join(LOGS, "bench_realism_sim", "facing", "facing.json")))
        w.macro("facingClips", str(len({r["clip"] for r in recs})))
        # the same people under each control (paired by clip and render box): McNemar against blur control for the
        # people facing the camera in the render; and how often each control turns a person facing away around
        people = defaultdict(dict)
        for r in recs:
            people[(r["clip"], tuple(r["box"]))][r["control"]] = r
        for ctrl in ("depth", "edge"):
            pairs = [(v[ctrl], v["blur"]) for v in people.values() if ctrl in v and "blur" in v
                     and v["blur"]["render"] == "toward" and v[ctrl].get("transfer") and v["blur"].get("transfer")]
            kept = np.array([c_["transfer"] == c_["render"] for c_, _ in pairs])
            kept_blur = np.array([b_["transfer"] == b_["render"] for _, b_ in pairs])
            C = ctrl.capitalize()
            w.macro(f"facingPaired{C}", f"{int(kept.sum())} of {len(pairs)}")
            w.macro(f"facingPaired{C}Blur", f"{int(kept_blur.sum())}")
            w.macro(f"facingPaired{C}P", p_expr(mcnemar(kept_blur, kept)))
        for ctrl in ("depth", "edge", "blur"):
            away = [v[ctrl] for v in people.values() if ctrl in v and v[ctrl]["render"] == "away" and v[ctrl].get("transfer")]
            w.macro(f"facingAwayTurned{ctrl.capitalize()}", f"{sum(r['transfer'] != r['render'] for r in away)} of {len(away)}")


REALISM_MODELS = {"qwen3.5-27b": "Qwen", "gemma-4-31b": "Gemma"}
REALISM_NAV = {"citywalker": "CityWalker", "egoactor-8b": "EgoActor"}
REALISM_NAV_MORE = {"lightnav-0": "LightNav", "internvla-n1-s2": "InternSys"}  # (exploratory: plan_realism_cl_nav_more)


def realism_cl_part(w):
    """The closed-loop realism track (``run.py --transfer_stream``; logs/bench_realism_cl): each model with the
    interface at the 0.4 s clock sees renders or their streamed Cosmos3-Nano-Sim-Transfer transfers (edge control) on
    the same goal-track episodes; outcomes paired by episode, Holm over the models. And the offline choice of that
    control (``facing_stream.py``: continuous, correctly timed transfers of logged head views)."""
    from realism_cl import compare, load as load_cl

    root = os.path.join(LOGS, "bench_realism_cl")
    results = {}
    for key, tag in REALISM_MODELS.items():
        render, _ = load_cl(root, f"{key}-vlmnav_pai04_render")
        transfer, tm = load_cl(root, f"{key}-vlmnav_pai04_transfer-edge")
        keys = sorted(set(render) & set(transfer))
        if len(keys) < 192:  # (both arms complete: two setups x three seeds x 32 robots)
            continue
        assert all(render[k][f] == transfer[k][f] for k in keys for f in ("kind", "level", "start_dist")), \
            f"{key}: paired episodes differ in their initial conditions"
        results[tag] = (compare(render, transfer, keys, np.random.default_rng(0)), tm)
    tags = list(results)
    for outcome in ("success", "pedestrian", "structure", "roadway", "time_out"):
        adjusted = holm([results[t][0][outcome]["p_mcnemar"] for t in tags]) if tags else []
        O = "".join(part.capitalize() for part in outcome.split("_"))
        for t, ph in zip(tags, adjusted):
            v = results[t][0][outcome]
            w.macro(f"realism{t}{O}Render", f"{pct(v['render'] / v['n'], 1)}\\%")
            w.macro(f"realism{t}{O}Transfer", f"{pct(v['transfer'] / v['n'], 1)}\\%")
            w.macro(f"realism{t}{O}Diff", signed(v["diff"], 1))
            w.macro(f"realism{t}{O}DiffCI", f"[{signed(v['diff_ci'][0], 1)}, {signed(v['diff_ci'][1], 1)}]")
            w.macro(f"realism{t}{O}P", p_expr(v["p_mcnemar"]))
            w.macro(f"realism{t}{O}PHolm", p_expr(ph, "Holm"))
            w.macro(f"realism{t}{O}DiffCINinety", f"[{signed(v['diff_ci90'][0], 1)}, {signed(v['diff_ci90'][1], 1)}]")
            w.macro(f"realism{t}{O}Equivalent", "equivalent" if -0.10 < v["diff_ci90"][0] and v["diff_ci90"][1] < 0.10
                    else "not shown equivalent")
            w.macro(f"realism{t}{O}EquivalentFive", "equivalent" if -0.05 < v["diff_ci90"][0] and v["diff_ci90"][1] < 0.05
                    else "not shown equivalent")
    # one phrase for both models with the interface (two one-sided tests on success, +-10 planned, +-5 post hoc)
    if all(t in results for t in ("Qwen", "Gemma")):
        names = {"Qwen": "Qwen3.5-27B", "Gemma": "Gemma~4"}
        for margin, suffix in ((0.10, ""), (0.05, "Five")):
            eq = [t for t in ("Qwen", "Gemma") if -margin < results[t][0]["success"]["diff_ci90"][0]
                  and results[t][0]["success"]["diff_ci90"][1] < margin]
            phrase = ("equivalent for both models" if len(eq) == 2 else
                      f"equivalent for {names[eq[0]]} but not shown equivalent for "
                      f"{names[next(t for t in ('Qwen', 'Gemma') if t not in eq)]}" if eq else
                      "not shown equivalent for either model")
            w.macro(f"realismSuccessEquivalentBoth{suffix}", phrase)
    # the exploratory named-action arm (no Holm family with the planned comparison)
    named = rep = None
    render, _ = load_cl(root, "qwen3.5-27b-named04_render")
    transfer, tm_named = load_cl(root, "qwen3.5-27b-named04_transfer-edge")
    keys = sorted(set(render) & set(transfer))
    if len(keys) >= 192:
        named = compare(render, transfer, keys, np.random.default_rng(0))
        for outcome in ("success", "pedestrian", "structure"):
            v, O = named[outcome], outcome.capitalize()
            w.macro(f"realismQwenNamed{O}Render", f"{pct(v['render'] / v['n'], 1)}\\%")
            w.macro(f"realismQwenNamed{O}Transfer", f"{pct(v['transfer'] / v['n'], 1)}\\%")
            w.macro(f"realismQwenNamed{O}Diff", signed(v["diff"], 1))
            w.macro(f"realismQwenNamed{O}DiffCI", f"[{signed(v['diff_ci'][0], 1)}, {signed(v['diff_ci'][1], 1)}]")
            w.macro(f"realismQwenNamed{O}P", p_expr(v["p_mcnemar"]))
    # its pre-specified replication on seeds 4-6 (plan_realism_cl_named_rep.md), and seeds 1-6 pooled (descriptive)
    rep_r, _ = load_cl(root, "qwen3.5-27b-named04rep_render")
    rep_t, tm_rep = load_cl(root, "qwen3.5-27b-named04rep_transfer-edge")
    rep_keys = sorted(set(rep_r) & set(rep_t))
    if len(rep_keys) >= 192:
        rep = compare(rep_r, rep_t, rep_keys, np.random.default_rng(0))
        for outcome in ("success", "pedestrian"):
            v, O = rep[outcome], outcome.capitalize()
            w.macro(f"realismQwenNamedRep{O}Render", f"{pct(v['render'] / v['n'], 1)}\\%")
            w.macro(f"realismQwenNamedRep{O}Transfer", f"{pct(v['transfer'] / v['n'], 1)}\\%")
            w.macro(f"realismQwenNamedRep{O}Diff", signed(v["diff"], 1))
            w.macro(f"realismQwenNamedRep{O}DiffCI", f"[{signed(v['diff_ci'][0], 1)}, {signed(v['diff_ci'][1], 1)}]")
            w.macro(f"realismQwenNamedRep{O}P", p_expr(v["p_mcnemar"]))
        if len(keys) >= 192:
            assert not set(keys) & set(rep_keys), "replication episodes overlap the exploratory arm's"
            all_r, all_t = {**render, **rep_r}, {**transfer, **rep_t}
            all_keys = sorted(set(keys) | set(rep_keys))
            assert all(all_r[k][f] == all_t[k][f] for k in all_keys for f in ("kind", "level", "start_dist"))
            pooled = compare(all_r, all_t, all_keys, np.random.default_rng(0))
            w.macro("realismQwenNamedAllN", str(len(all_keys)))
            for outcome in ("success", "pedestrian"):
                v, O = pooled[outcome], outcome.capitalize()
                w.macro(f"realismQwenNamedAll{O}Diff", signed(v["diff"], 1))
                w.macro(f"realismQwenNamedAll{O}DiffCI", f"[{signed(v['diff_ci'][0], 1)}, {signed(v['diff_ci'][1], 1)}]")
        w.macro("realismQwenNamedTicks", f"{sum(m['transfer_ticks'] for m in tm_named + tm_rep):,}".replace(",", "{,}"))
        w.macro("realismQwenNamedOffViews", str(sum(m.get("transfer_lagged_views", 0) + m.get("transfer_missing_views", 0)
                                                    for m in tm_named + tm_rep)))
    # navigation models on the raw image, at the 0.4 s clock (plan_realism_cl_nav.md): Holm over the two models
    nav = {}
    for key, tag in REALISM_NAV.items():
        render, _ = load_cl(root, f"{key}-grid04_render")
        transfer, tm = load_cl(root, f"{key}-grid04_transfer-edge")
        keys_nav = sorted(set(render) & set(transfer))
        if len(keys_nav) < 192:
            continue
        assert all(render[k][f] == transfer[k][f] for k in keys_nav for f in ("kind", "level", "start_dist")), \
            f"{key}: paired episodes differ in their initial conditions"
        nav[tag] = (compare(render, transfer, keys_nav, np.random.default_rng(0)), tm)
    for outcome in ("success", "pedestrian", "structure"):
        adjusted = holm([nav[t][0][outcome]["p_mcnemar"] for t in nav]) if nav else []
        O = outcome.capitalize()
        for t, ph in zip(nav, adjusted):
            v = nav[t][0][outcome]
            w.macro(f"realism{t}{O}Render", f"{pct(v['render'] / v['n'], 1)}\\%")
            w.macro(f"realism{t}{O}Transfer", f"{pct(v['transfer'] / v['n'], 1)}\\%")
            w.macro(f"realism{t}{O}Diff", signed(v["diff"], 1))
            w.macro(f"realism{t}{O}DiffCI", f"[{signed(v['diff_ci'][0], 1)}, {signed(v['diff_ci'][1], 1)}]")
            w.macro(f"realism{t}{O}P", p_expr(v["p_mcnemar"]))
            w.macro(f"realism{t}{O}PHolm", p_expr(ph, "Holm"))
    for t in list(nav):  # (roadway entry, not a planned outcome: exploratory, unadjusted)
        v = nav[t][0]["roadway"]
        w.macro(f"realism{t}RoadwayRender", f"{pct(v['render'] / v['n'], 1)}\\%")
        w.macro(f"realism{t}RoadwayTransfer", f"{pct(v['transfer'] / v['n'], 1)}\\%")
        w.macro(f"realism{t}RoadwayDiff", signed(v["diff"], 1))
        w.macro(f"realism{t}RoadwayDiffCI", f"[{signed(v['diff_ci'][0], 1)}, {signed(v['diff_ci'][1], 1)}]")
        w.macro(f"realism{t}RoadwayP", p_expr(v["p_mcnemar"]))
    for key, tag in REALISM_NAV_MORE.items():  # (exploratory arms: unadjusted p-values, no Holm family)
        render, _ = load_cl(root, f"{key}-grid04_render")
        transfer, tm = load_cl(root, f"{key}-grid04_transfer-edge")
        keys_nav = sorted(set(render) & set(transfer))
        if len(keys_nav) < 192:
            continue
        assert all(render[k][f] == transfer[k][f] for k in keys_nav for f in ("kind", "level", "start_dist")), \
            f"{key}: paired episodes differ in their initial conditions"
        nav[tag] = (compare(render, transfer, keys_nav, np.random.default_rng(0)), tm)
        for outcome in ("success", "pedestrian", "structure", "roadway"):
            v, O = nav[tag][0][outcome], outcome.capitalize()
            w.macro(f"realism{tag}{O}Render", f"{pct(v['render'] / v['n'], 1)}\\%")
            w.macro(f"realism{tag}{O}Transfer", f"{pct(v['transfer'] / v['n'], 1)}\\%")
            w.macro(f"realism{tag}{O}Diff", signed(v["diff"], 1))
            w.macro(f"realism{tag}{O}DiffCI", f"[{signed(v['diff_ci'][0], 1)}, {signed(v['diff_ci'][1], 1)}]")
            w.macro(f"realism{tag}{O}P", p_expr(v["p_mcnemar"]))
    # the onboard camera tracker on the image the model sees (plan_realism_cl_camera.md, _gemma amendment): Holm over the
    # two models for the primary (pedestrian contact) and secondary (success) outcomes
    cams = {}
    for key, tag in (("qwen3.5-27b", "QwenCam"), ("gemma-4-31b", "GemmaCam")):
        render, _ = load_cl(root, f"{key}-vlmnav_pai04cam_render")
        transfer, tm_cam = load_cl(root, f"{key}-vlmnav_pai04cam_transfer-edge")
        keys_cam = sorted(set(render) & set(transfer))
        if len(keys_cam) < 192:
            continue
        assert all(render[k][f] == transfer[k][f] for k in keys_cam for f in ("kind", "level", "start_dist"))
        cams[tag] = compare(render, transfer, keys_cam, np.random.default_rng(0))
        nav[tag] = (cams[tag], tm_cam)
        for cond in ("render", "transfer-edge"):  # (the tracker against the truth at each decision)
            found = seen = false = far = tracked = 0
            for path in glob.glob(os.path.join(root, f"{key}-vlmnav_pai04cam_{cond}", "*-s*", "perception.jsonl")):
                for line in open(path):
                    r = json.loads(line)
                    truth = [q for q in r["truth"] if q[0] > 0 and abs(math.atan2(q[1], q[0])) <= math.radians(45)
                             and math.hypot(q[0], q[1]) <= 8.0]
                    for q in truth:
                        seen += 1
                        found += any(math.hypot(q[0] - p[0], q[1] - p[1]) <= 1.0 for p in r["tracked"])
                    for p in r["tracked"]:
                        tracked += 1
                        gap = min((math.hypot(q[0] - p[0], q[1] - p[1]) for q in r["truth"]), default=math.inf)
                        false += gap > 1.0
                        far += gap > 4.0  # (no person within 4 m: a person where the simulator has none)
            if seen:
                C = "Render" if cond == "render" else "Transfer"
                lo, hi = wilson(found, seen)
                w.macro(f"realism{tag}Recall{C}", f"{pct(found / seen)}\\%")
                w.macro(f"realism{tag}Recall{C}CI", f"[{pct(lo)}, {pct(hi)}]")
                if tracked:
                    lo, hi = wilson(false, tracked)
                    w.macro(f"realism{tag}False{C}", f"{pct(false / tracked)}\\%")
                    w.macro(f"realism{tag}False{C}CI", f"[{pct(lo)}, {pct(hi)}]")
                    w.macro(f"realism{tag}FarFalse{C}", f"{100 * far / tracked:.1f}\\%")
    for outcome in ("success", "pedestrian", "structure"):
        tags_cam = list(cams)
        adjusted = holm([cams[t][outcome]["p_mcnemar"] for t in tags_cam]) if len(tags_cam) == 2 else \
            [cams[t][outcome]["p_mcnemar"] for t in tags_cam]  # (one model only: unadjusted, as in the plan)
        O = outcome.capitalize()
        for t, ph in zip(tags_cam, adjusted):
            v = cams[t][outcome]
            w.macro(f"realism{t}{O}Render", f"{pct(v['render'] / v['n'], 1)}\\%")
            w.macro(f"realism{t}{O}Transfer", f"{pct(v['transfer'] / v['n'], 1)}\\%")
            w.macro(f"realism{t}{O}Diff", signed(v["diff"], 1))
            w.macro(f"realism{t}{O}DiffCI", f"[{signed(v['diff_ci'][0], 1)}, {signed(v['diff_ci'][1], 1)}]")
            w.macro(f"realism{t}{O}P", p_expr(v["p_mcnemar"]))
            w.macro(f"realism{t}{O}PHolm", p_expr(ph, "Holm") if len(tags_cam) == 2 else p_expr(ph))
    bench_data = Data(["bench"])
    for key, tag in {**REALISM_NAV, **REALISM_NAV_MORE}.items():  # (the render arm at 0.4 s against the benchmark)
        render, _ = load_cl(root, f"{key}-grid04_render")
        native = {(s, e["seed"], e["env"]): e for s in ("sidewalk", "crossing")
                  for e in bench_data.eps(key, s, "goal", {1, 2, 3})}  # (goal track only)
        both = sorted(set(render) & set(native))
        if len(both) >= 192:
            w.macro(f"realism{tag}NativeSucc", f"{pct(np.mean([native[k]['outcome'] == 'goal_reached' for k in both]))}\\%")
            w.macro(f"realism{tag}GridSucc", f"{pct(np.mean([render[k]['outcome'] == 'goal_reached' for k in both]))}\\%")
    for t, (_, tm) in nav.items():
        w.macro(f"realism{t}Ticks", f"{sum(m['transfer_ticks'] for m in tm):,}".replace(",", "{,}"))
        w.macro(f"realism{t}OffViews", str(sum(m.get("transfer_lagged_views", 0) + m.get("transfer_missing_views", 0)
                                               for m in tm)))
    rows = []  # (supplement: per model, pooled and per setup, success and pedestrian contact under both conditions)
    names = {"Qwen": "Qwen3.5-27B, \\PAI", "Gemma": "Gemma~4, \\PAI",
             "QwenNamed": "Qwen3.5-27B, named actions",
             "QwenNamedRep": "Qwen3.5-27B, named actions, seeds 4--6",
             "CityWalker": "CityWalker", "EgoActor": "EgoActor-8B",
             "LightNav": "LightNav-0", "InternSys": "InternVLA-N1 (System 2)",
             "QwenCam": "Qwen3.5-27B, \\PAI, camera tracker",
             "GemmaCam": "Gemma~4, \\PAI, camera tracker"}
    labels = {**{tag: (f"{key}-vlmnav_pai04_render", f"{key}-vlmnav_pai04_transfer-edge")
                 for key, tag in REALISM_MODELS.items() if tag in results},
              **({"QwenNamed": ("qwen3.5-27b-named04_render", "qwen3.5-27b-named04_transfer-edge")}
                 if len(keys) >= 192 else {}),
              **({"QwenNamedRep": ("qwen3.5-27b-named04rep_render", "qwen3.5-27b-named04rep_transfer-edge")}
                 if len(rep_keys) >= 192 else {}),
              **{tag: (f"{key}-grid04_render", f"{key}-grid04_transfer-edge")
                 for key, tag in {**REALISM_NAV, **REALISM_NAV_MORE}.items() if tag in nav},
              **{tag: (f"{key}-vlmnav_pai04cam_render", f"{key}-vlmnav_pai04cam_transfer-edge")
                 for key, tag in (("qwen3.5-27b", "QwenCam"), ("gemma-4-31b", "GemmaCam")) if tag in nav}}
    for tag, (rlabel, tlabel) in labels.items():
        render, _ = load_cl(root, rlabel)
        transfer, _ = load_cl(root, tlabel)
        keys = sorted(set(render) & set(transfer))
        for scope in ("both", "sidewalk", "crossing"):
            sel = keys if scope == "both" else [k for k in keys if k[0] == scope]
            v = compare(render, transfer, sel, np.random.default_rng(0))
            cells = []
            for o in ("success", "pedestrian"):
                x = v[o]
                cells.append(f"{pct(x['render'] / x['n'], 1)} & {pct(x['transfer'] / x['n'], 1)} & {signed(x['diff'], 1)} "
                             f"[{signed(x['diff_ci'][0], 1)}, {signed(x['diff_ci'][1], 1)}] & {fmt_p(x['p_mcnemar'])}")
            for o in ("structure", "roadway"):  # (the other failures: the change only)
                x = v[o]
                cells.append(f"{signed(x['diff'], 1)} [{signed(x['diff_ci'][0], 1)}, {signed(x['diff_ci'][1], 1)}]")
            rows.append(f"{names[tag] if scope == 'both' else ''} & {scope if scope != 'both' else 'both setups'} & "
                        f"{len(sel)} & " + " & ".join(cells) + " \\\\")
    if rows:
        w.table("realism_cl.tex", rows)
    for t in tags:
        compared, tm = results[t]
        w.macro(f"realism{t}N", str(compared["success"]["n"]))
        w.macro(f"realism{t}Ticks", f"{sum(m['transfer_ticks'] for m in tm):,}".replace(",", "{,}"))
        w.macro(f"realism{t}OffViews", str(sum(m.get("transfer_lagged_views", 0) + m.get("transfer_missing_views", 0)
                                               for m in tm)))
        w.macro(f"realism{t}TickS", f"{np.mean([m['transfer_tick_s'] for m in tm]):.1f}")
    arms = [  # (label, result, planned, with the planned +-10-point equivalence margin on success)
        ("Qwen3.5-27B (PAI)", results.get("Qwen", (None,))[0], True, True),
        ("Gemma 4 31B (PAI)", results.get("Gemma", (None,))[0], True, True),
        ("Qwen3.5-27B (named, test)", named, False, False),
        ("Qwen3.5-27B (named, repl.)", rep, True, False),
        ("CityWalker", nav.get("CityWalker", (None,))[0], True, False),
        ("EgoActor-8B", nav.get("EgoActor", (None,))[0], True, False),
        ("LightNav-0", nav.get("LightNav", (None,))[0], False, False),
        ("InternVLA-N1 (Sys. 2)", nav.get("InternSys", (None,))[0], False, False),
        ("Qwen3.5-27B (PAI, cam.)", nav.get("QwenCam", (None,))[0], True, False),
        ("Gemma 4 31B (PAI, cam.)", nav.get("GemmaCam", (None,))[0], True, False)]
    realism_arms_figure(w, [a for a in arms if a[1] is not None])
    realism_cl_figure(w)
    realism_examples_figure(w)
    realism_detect_figure(w)
    path = os.path.join(LOGS, "bench_realism_v2", "stream_check", "check.json")
    if os.path.exists(path):  # (a stream of ticks against the full-clip request: the largest difference of any pixel)
        check = json.load(open(path))
        w.macro("streamExactMaxAbs", f"{max(v['max_abs'] for v in check.values()):g}")
    path = os.path.join(LOGS, "bench_realism_v2", "facing", "summary.json")
    if os.path.exists(path):
        summ = json.load(open(path))
        rows = []
        for ctrl in ("depth", "edge", "blur"):
            a, t = summ[f"{ctrl}_all"], summ[f"{ctrl}_toward"]
            C = ctrl.capitalize()
            w.macro(f"facingCont{C}Toward", f"{pct(t['rate'])}\\%")
            w.macro(f"facingCont{C}TowardCI", f"[{pct(t['lo'])}, {pct(t['hi'])}]")
            w.macro(f"facingCont{C}TowardN", f"{t['kept']} of {t['n']}")
            w.macro(f"facingCont{C}All", f"{pct(a['rate'])}\\%")
            w.macro(f"facingCont{C}AllCI", f"[{pct(a['lo'])}, {pct(a['hi'])}]")
            rows.append(f"{C} & {a['n']} & {pct(a['rate'])} [{pct(a['lo'])}, {pct(a['hi'])}] & {t['n']} & "
                        f"{pct(t['rate'])} [{pct(t['lo'])}, {pct(t['hi'])}] \\\\")
        w.table("facing_cont.tex", rows)
        for a_, b_ in (("depth", "edge"), ("depth", "blur"), ("edge", "blur")):
            v = summ[f"paired_{a_}_{b_}_toward"]
            w.macro(f"facingContP{a_.capitalize()}{b_.capitalize()}", p_expr(v["p_mcnemar"]))


LEADERBOARD = (  # (group, controller, interface, log root, label, macro tag)
    ("References", "Stand still", "", "bench", "idle", "Idle"),
    ("References", "Walk straight", "", "bench", "forward", "Straight"),
    ("References", "Blind goal seeker", "", "bench", "goal_seeker", "Seeker"),
    ("References", "Fixed rule", "VLMnav", "bench", "vlmnav_rule", "RuleVlmnav"),
    ("References", "Fixed rule", "PAI", "bench_test", "vlmnav-rule_full", "RulePai"),
    ("References", "Dynamic-window planner", "PAI inputs", "bench_test", "dwa-route_full", "Dwa"),
    ("References", "ORCA", "PAI inputs", "bench_test", "orca_full", "Orca"),
    ("References", "RL policy, privileged state", "", "bench", "rl_teacher", "Teacher"),
    ("References", "RL policy, lidar", "", "bench_students", "rl_lidar_student", "Lidar"),
    ("References", "RL policy, depth camera", "", "bench_students", "rl_camera_student", "Depth"),
    ("Game agent", "GameScaling-9B", "native", "bench", "gamescaling-9b-s3", "GameScaling"),
    ("Navigation models", "EgoActor-8B", "native", "bench", "egoactor-8b", "EgoActor"),
    ("Navigation models", "InternVLA-N1 (System 2)", "native", "bench", "internvla-n1-s2", "InternSys"),
    ("Navigation models", "InternVLA-N1 (dual system)", "native", "bench", "internvla-n1-dual", "InternDual"),
    ("Navigation models", "LightNav-0", "native", "bench", "lightnav-0", "LightNav"),
    ("Navigation models", "CityWalker", "native", "bench", "citywalker", "CityWalker"),
    ("Embodied reasoning models", "MiMo-Embodied-7B", "named actions", "bench", "mimo-embodied-7b", "MimoNamed"),
    ("Embodied reasoning models", "MiMo-Embodied-7B", "VLMnav", "bench", "mimo-embodied-7b-vlmnav", "MimoVlmnav"),
    ("Embodied reasoning models", "MiMo-Embodied-7B", "PAI", "bench_e2", "mimo-embodied-7b-vlmnav_full", "MimoPai"),
    ("Embodied reasoning models", "Embodied-R1.5-8B", "VLMnav", "bench", "embodied-r1.5-vlmnav", "EmbodiedVlmnav"),
    ("Embodied reasoning models", "Embodied-R1.5-8B", "PAI", "bench_e2", "embodied-r1.5-vlmnav_full", "EmbodiedPai"),
    ("Embodied reasoning models", "UnifoLM-ER-1-4B", "VLMnav", "bench", "unifolm-er-1-vlmnav", "UnifolmVlmnav"),
    ("Embodied reasoning models", "UnifoLM-ER-1-4B", "PAI", "bench_e2", "unifolm-er-1-vlmnav_full", "UnifolmPai"),
    ("Embodied reasoning models", "Hy-Embodied-VLM-1.0", "VLMnav", "bench", "hy-embodied-vlmnav", "HyVlmnav"),
    ("Embodied reasoning models", "Hy-Embodied-VLM-1.0", "PAI", "bench_e2", "hy-embodied-vlmnav_full", "HyPai"),
    ("Embodied reasoning models", "Hy-Embodied-VLM-1.0", "PAI w/o steps", "bench_e2", "hy-embodied-vlmnav_nosteps",
     "HyPaiNoSteps"),
)
for _key, _name, _tag in (("qwen3.5-9b", "Qwen3.5-9B", "QwenNine"), ("qwen3.5-27b", "Qwen3.5-27B", "QwenMid"),
                          ("qwen3.5-122b", "Qwen3.5-122B-A10B", "QwenLarge"), ("qwen3.8-27b", "Qwen3.8-27B", "QwenNew"),
                          ("qwen3.8-flash", "Qwen3.8-Flash-Next", "QwenFlash"), ("gemma-4-31b", "Gemma 4 31B", "Gemma")):
    _pai = (("bench_test", f"{_key}-vlmnav_{FULL}") if _key in ("qwen3.5-27b", "gemma-4-31b")
            else ("bench_e2", f"{_key}-vlmnav_full"))
    LEADERBOARD += (("General vision-language models", _name, "named actions", "bench", _key, f"{_tag}Named"),
                    ("General vision-language models", _name, "VLMnav", "bench", f"{_key}-vlmnav", f"{_tag}Vlmnav"),
                    ("General vision-language models", _name, "PAI", *_pai, f"{_tag}Pai"))


REALISM_FIGURE = ("qwen3.5-27b-vlmnav_pai04_transfer-edge", "sidewalk-goal-s1", (0.5,))
"""The transfer run, cell and decisions (fractions of robot 0's recorded decisions) of the realism figure."""


def realism_arms_figure(w, arms):
    """Every arm of the closed-loop realism track: transfer minus render (points) in success and in pedestrian contact on
    the same episodes, with 95% bootstrap intervals (filled: planned comparisons, including the named-action
    replication; open: exploratory arms); shaded: the planned +-10-point equivalence margin of the arms it applies to
    (success with the interface and ideal tracks)."""
    if not arms:
        return
    plt = _plt()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 0.72 + 0.18 * len(arms)), sharey=True, constrained_layout=True)
    ys = np.arange(len(arms))[::-1]
    for ax, outcome, title in zip(axes, ("success", "pedestrian"), ("Success Rate", "Pedestrian Contact")):
        if outcome == "success":
            for y, arm in zip(ys, arms):
                if arm[3]:
                    ax.fill_between([-10, 10], y - 0.5, y + 0.5, color="#E8ECF0", zorder=0, lw=0)
        ax.axvline(0, color="#888888", lw=0.6, zorder=1)
        for y, (name, result, planned, _) in zip(ys, arms):
            v = result[outcome]
            lo, hi = (100 * x for x in v["diff_ci"])
            ax.plot([lo, hi], [y, y], color="#0072B2", lw=1.4, alpha=0.45, solid_capstyle="round", zorder=2)
            ax.plot(100 * v["diff"], y, "o", ms=3.3, zorder=3, color="#0072B2",
                    **({} if planned else {"mfc": "white", "mew": 0.9}))
        ax.set_xlim(-18, 18)
        ax.set_ylim(ys.min() - 0.6, ys.max() + 0.6)
        ax.set_xticks([-10, 0, 10])
        ax.set_title(title, pad=3, fontweight="medium")
        ax.grid(axis="x", color="#EEEEEE", lw=0.5, zorder=0)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys, [a[0] for a in arms])
    fig.supxlabel("Transfer $-$ Render (percentage points)", fontsize=7)
    handles = [Line2D([], [], marker="o", ls="", ms=3.2, color="#0072B2", label="Pre-specified"),
               Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec="#0072B2", mew=0.9, label="Exploratory"),
               Patch(facecolor="#E8ECF0", edgecolor="none", label=r"$\pm$10 pp margin")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, fontsize=5.5, frameon=False,
               handletextpad=0.3, columnspacing=0.8)
    fig.savefig(os.path.join(w.out, "figures", "realism_arms.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def realism_cl_figure(w):
    """Figure: the head camera's render (top) and what the model saw at the same decision (bottom: the streamed transfer
    with the interface's arrows), at three decisions of robot 0."""
    label, cell, fractions = REALISM_FIGURE
    path = os.path.join(LOGS, "bench_realism_cl", label, cell, "robot_0.mp4")
    if not os.path.exists(os.path.join(LOGS, "bench_realism_cl", label, cell, "metrics.json")):
        return
    import imageio.v2 as iio

    frames = [np.asarray(f) for f in iio.get_reader(path)]
    frame = frames[min(len(frames) - 1, int(fractions[0] * len(frames)))]  # (one decision, larger)
    h, half = frame.shape[0] - 22, frame.shape[1] // 2  # (the info bar below; render | model's view)
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.10))
    for ax, image, title in zip(axes, (frame[:h, :half], frame[:h, half:]),
                                ("Simulated Render", "Streamed Video Transfer")):
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(title, fontsize=6.8, pad=2.5)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.005, wspace=0.03)
    fig.savefig(os.path.join(w.out, "figures", "realism_cl.pdf"), dpi=300)
    plt.close(fig)


REALISM_DETECT = ("qwen3.5-27b-vlmnav_pai04cam_transfer-edge", "crossing-goal-s3", 0, 3)
"""Supplement figure: the camera tracker's person detector on the render and on the transferred frame of one decision
(label, cell, robot, decision index in its recorded view)."""


def realism_detect_figure(w):
    """Supplement: the COCO person detector of the onboard camera tracker (score >= 0.7) on the render (left) and on the
    streamed transfer the model received (right) at one decision of a camera-tracker transfer run."""
    label, cell, robot, k = REALISM_DETECT
    path = os.path.join(LOGS, "bench_realism_cl", label, cell, f"robot_{robot}.mp4")
    if not os.path.exists(os.path.join(LOGS, "bench_realism_cl", label, cell, "metrics.json")):
        return
    import imageio.v2 as iio
    import torch
    import torchvision

    frame = np.asarray(iio.get_reader(path).get_data(k))
    h, half = frame.shape[0] - 22, frame.shape[1] // 2  # (an info bar below; render | model's view)
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    det = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights).eval()
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 1.75))
    for ax, image, title in zip(axes, (frame[:h, :half], frame[:h, half:]), ("render", "streamed transfer")):
        with torch.no_grad():
            r = det([weights.transforms()(torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1))])[0]
        ax.imshow(image)
        for b, lab, s in zip(r["boxes"].numpy(), r["labels"].numpy(), r["scores"].numpy()):
            if lab == 1 and s >= 0.7:
                ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#D55E00", lw=1.0))
        ax.axis("off")
        ax.set_title(title, fontsize=7, pad=2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.005, wspace=0.03)
    fig.savefig(os.path.join(w.out, "figures", "realism_detect.pdf"), dpi=300)
    plt.close(fig)


REALISM_EXAMPLES = (("citywalker-grid04_transfer-edge", "sidewalk-goal-s2", 1),
                    ("citywalker-grid04_transfer-edge", "crossing-goal-s1", 0),
                    ("citywalker-grid04_transfer-edge", "crossing-goal-s1", 1),
                    ("citywalker-grid04_transfer-edge", "crossing-goal-s2", 0))
"""Supplement figure: render and streamed transfer at the middle decision of these episodes (label, cell, robot)."""


def realism_examples_figure(w):
    """Supplement: larger pairs of the head camera's render (left) and its streamed transfer as the model received it
    (right; a navigation model's runs, so no arrows are drawn), at the middle decision of four episodes."""
    import imageio.v2 as iio

    pairs = []
    for label, cell, robot in REALISM_EXAMPLES:
        path = os.path.join(LOGS, "bench_realism_cl", label, cell, f"robot_{robot}.mp4")
        if not os.path.exists(os.path.join(LOGS, "bench_realism_cl", label, cell, "metrics.json")):
            return
        frames = [np.asarray(f) for f in iio.get_reader(path)]
        frame = frames[len(frames) // 2]
        h, half = frame.shape[0] - 22, frame.shape[1] // 2  # (an info bar below; render | model's view)
        pairs.append((frame[:h, :half], frame[:h, half:]))
    plt = _plt()
    fig, axes = plt.subplots(len(pairs), 2, figsize=(6.0, 1.6 * len(pairs)))
    for r, (render, transfer) in enumerate(pairs):
        for c, image in enumerate((render, transfer)):
            axes[r, c].imshow(image)
            axes[r, c].axis("off")
    axes[0, 0].set_title("render", fontsize=7, pad=2)
    axes[0, 1].set_title("streamed transfer, as the model received it", fontsize=7, pad=2)
    fig.subplots_adjust(left=0.003, right=0.997, top=0.965, bottom=0.003, wspace=0.02, hspace=0.04)
    fig.savefig(os.path.join(w.out, "figures", "realism_examples.pdf"), dpi=250)
    plt.close(fig)


def leaderboard_counts(w):
    """The models and model-interface configurations evaluated (the leaderboard's rows without the references and the
    post hoc variant without steps)."""
    rows = [r for r in LEADERBOARD if r[0] != "References" and r[2] != "PAI w/o steps"]
    # (InternVLA-N1's dual system and its System 2 alone are two configurations of one model)
    w.macro("numModels", str(len({re.sub(r" \((dual system|System 2)\)$", "", r[1]) for r in rows})))
    w.macro("numConfigs", str(len(rows)))


def leaderboard_part(w):
    """Every controller on the same episodes (96 per cell; initial conditions identical across all runs): success per
    setup and track, success pooled over the goal track's setups, and the share of episodes ending in pedestrian contact
    on each track the controller ran (Wilson 95% intervals). The table's rows and a macro per row and number."""
    leaderboard_counts(w)
    rows, group, roots, goal_rates = [], None, {}, {}
    for grp, name, interface, root, label, tag in LEADERBOARD:
        data = roots.setdefault(root, Data([root]))
        cells = {(setup, track): data.eps(label, setup, track) for setup in ("sidewalk", "crossing")
                 for track in ("goal", "language")}
        cells = {k: v for k, v in cells.items() if len(v) == 96}
        if not cells:
            continue
        if grp != group:  # (the first group's label follows the header's rule directly)
            rows.append(("\\midrule\n" if group is not None else "")
                        + f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{grp}}}}} \\\\")
            group = grp
        succ = {k: rate(v)[0] for k, v in cells.items()}
        goal = cells.get(("sidewalk", "goal"), []) + cells.get(("crossing", "goal"), [])
        lang = cells.get(("sidewalk", "language"), []) + cells.get(("crossing", "language"), [])
        g, glo, ghi, gn = rate(goal) if goal else (None, None, None, 0)

        def contact(eps):  # (pedestrian contact over a track's two setups, with its interval; -- if not run)
            if len(eps) != 192:
                return "--", None
            p_, lo_, hi_, _ = rate(eps, "pedestrian_collision")
            return f"{pct(p_)}{{\\tiny\\,[{pct(lo_)},\\,{pct(hi_)}]}}", (p_, lo_, hi_)
        k_space = sum(space_success(e) for e in goal)
        slo, shi = wilson(k_space, len(goal)) if goal else (None, None)
        cell = lambda k: pct(succ[k]) if k in succ else "--"  # noqa: E731
        both = f"{pct(g)}{{\\tiny\\,[{pct(glo)},\\,{pct(ghi)}]}}" if gn == 192 else "--"
        space = (f"{pct(k_space / gn)}{{\\tiny\\,[{pct(slo)},\\,{pct(shi)}]}}" if gn == 192 else "--")
        ped_goal, ped_goal_rate = contact(goal)
        ped_lang, ped_lang_rate = contact(lang)
        rows.append(f"{name} & {interface} & {cell(('sidewalk', 'goal'))} & {cell(('crossing', 'goal'))} & {both} & "
                    f"{space} & {ped_goal} & {cell(('sidewalk', 'language'))} & {cell(('crossing', 'language'))} & "
                    f"{ped_lang} \\\\")
        if gn == 192:
            goal_rates[tag] = (g, glo, ghi)
            w.macro(f"lb{tag}Succ", f"{pct(g)}\\%")
            w.macro(f"lb{tag}SuccCI", f"[{pct(glo)}, {pct(ghi)}]")
            w.macro(f"lb{tag}Space", f"{pct(k_space / gn)}\\%")
            w.macro(f"lb{tag}SpaceCI", f"[{pct(slo)}, {pct(shi)}]")
        for suffix, r_ in (("Ped", ped_goal_rate), ("PedLang", ped_lang_rate)):  # (goal track; language track)
            if r_ is not None:
                w.macro(f"lb{tag}{suffix}", f"{pct(r_[0])}\\%")
                w.macro(f"lb{tag}{suffix}CI", f"[{pct(r_[1])}, {pct(r_[2])}]")
    w.table("leaderboard.tex", rows)
    if goal_rates:
        leaderboard_figure(w, goal_rates)


def leaderboard_figure(w, goal):
    """Success on the goal track (192 episodes per controller, both setups) with 95% Wilson intervals. Left: the
    navigation models and the references (including Route-ORCA); right: each vision-language model through named
    actions (triangle), VLMnav (open circle) and the interface (filled), each with its interval; lines: the blind goal
    seeker, DWA planner, privileged RL policy, and Route-ORCA."""
    plt = _plt()
    goal = dict(goal)
    ro_data = Data(["bench_planner/test"])
    ro_eps = [e for s in ("sidewalk", "crossing") for e in ro_data.eps("route_orca", s, "goal", {1, 2, 3})]
    if len(ro_eps) == 192:
        g_, lo_, hi_, _ = rate(ro_eps)
        goal["RouteOrca"] = (g_, lo_, hi_)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.9, 2.75), gridspec_kw={"width_ratios": [1, 1.25]})
    lines = (("Seeker", "Blind seeker", ":", "center", 0.0),
             ("Teacher", "RL (priv.)", "-.", "right", -1.2),
             ("RouteOrca", "Route-ORCA", "--", "left", 1.2))
    left_rows = [("CityWalker", "CityWalker"), ("LightNav", "LightNav-0"), ("InternSys", "InternVLA-N1 (Sys. 2)"),
                 ("InternDual", "InternVLA-N1 (dual)"), ("EgoActor", "EgoActor-8B"), (None, None),
                 ("Seeker", "Blind goal seeker"), ("RuleVlmnav", "Fixed rule (VLMnav)"), ("RulePai", "Fixed rule (PAI)"),
                 ("Dwa", "DWA planner"), ("Orca", "ORCA"), ("RouteOrca", "Route-ORCA"),
                 ("Lidar", "RL (LiDAR)"), ("Depth", "RL (depth)"), ("Teacher", "RL (privileged)")]
    empty = Data(["bench_nopeople"])
    empty_labels = {"CityWalker": "citywalker", "LightNav": "lightnav-0", "InternSys": "internvla-n1-s2",
                    "EgoActor": "egoactor-8b", "Seeker": "goal_seeker"}
    ys, labels, drew_empty = [], [], False
    for y, (tag, name) in enumerate(reversed(left_rows)):
        if tag is None or tag not in goal:
            continue
        g, lo, hi = goal[tag]
        color = "#0072B2" if tag in ("CityWalker", "LightNav", "InternSys", "InternDual", "EgoActor") else "#3C4043"
        left.plot([100 * lo, 100 * hi], [y, y], color=color, lw=1.6, alpha=0.35, solid_capstyle="round")
        left.plot(100 * g, y, "o", ms=3.4, color=color)
        eps = [e for s in ("sidewalk", "crossing") for e in empty.eps(empty_labels.get(tag, ""), s, "goal", {1, 2, 3})]
        if len(eps) == 192:
            left.plot(100 * rate(eps)[0], y, "s", ms=3.0, mfc="white", mec=color, mew=0.8)
            drew_empty = True
        ys.append(y)
        labels.append(name)
    left.set_yticks(ys, labels)
    models = [("QwenNine", "Qwen3.5-9B"), ("QwenMid", "Qwen3.5-27B"), ("QwenLarge", "Qwen3.5-122B-A10B"),
              ("QwenNew", "Qwen3.8-27B"), ("QwenFlash", "Qwen3.8-Flash-Next"), ("Gemma", "Gemma 4 31B"),
              ("Mimo", "MiMo-Embodied-7B"), ("Embodied", "Embodied-R1.5-8B"), ("Unifolm", "UnifoLM-ER-1-4B"),
              ("Hy", "Hy-Embodied-VLM-1.0")]
    ys, labels = [], []
    for y, (tag, name) in enumerate(reversed(models)):
        named, plain, full = (goal.get(f"{tag}{k}") for k in ("Named", "Vlmnav", "Pai"))
        if plain is None or full is None:
            continue
        if named is not None:
            right.plot([100 * named[1], 100 * named[2]], [y + 0.28] * 2, color="#888888", lw=1.1, alpha=0.4,
                       solid_capstyle="round")
            right.plot(100 * named[0], y + 0.28, "^", ms=3.0, color="#888888")
        right.plot([100 * plain[1], 100 * plain[2]], [y, y], color="#0072B2", lw=1.1, alpha=0.3, solid_capstyle="round")
        right.plot(100 * plain[0], y, "o", ms=3.2, mfc="white", mec="#0072B2", mew=0.9)
        right.plot([100 * full[1], 100 * full[2]], [y - 0.28] * 2, color="#0072B2", lw=1.6, alpha=0.4,
                   solid_capstyle="round")
        right.plot(100 * full[0], y - 0.28, "o", ms=3.4, color="#0072B2")
        if f"{tag}PaiNoSteps" in goal:
            right.plot(100 * goal[f"{tag}PaiNoSteps"][0], y - 0.28, "D", ms=2.6, mfc="white", mec="#0072B2", mew=0.8)
        ys.append(y)
        labels.append(name)
    right.set_yticks(ys, labels)
    left.set_title("(a) Navigation Models & References", fontsize=7.2, pad=14, fontweight="medium")
    right.set_title("(b) Vision-Language & Embodied Models", fontsize=7.2, pad=14, fontweight="medium")
    for ax in (left, right):
        top = ax.get_ylim()[1]
        for tag, name, style, align, dx in lines:
            if tag in goal:
                x = 100 * goal[tag][0]
                ax.axvline(x, color="#999999", lw=0.7, ls=style, zorder=0)
                ax.text(x + dx, top + 0.28, name, ha=align, va="bottom", fontsize=5.0, color="#555555")
        ax.set_xlim(0, 96)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_xlabel("Goal-Track Success Rate (%)")
        ax.grid(axis="x", color="#EEEEEE", lw=0.5, zorder=0)
        ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="^", ls="", ms=3.0, color="#888888", label="Named actions"),
               Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec="#0072B2", label="VLMnav"),
               Line2D([], [], marker="o", ls="", ms=3.4, color="#0072B2", label="PAI"),
               Line2D([], [], marker="D", ls="", ms=2.6, mfc="white", mec="#0072B2", label="PAI (w/o steps)")]
    right.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=5.5, frameon=False,
                 handletextpad=0.2, columnspacing=0.9)
    if drew_empty:
        left.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.4, color="#3C4043", label="Standard crowd"),
                             Line2D([], [], marker="s", ls="", ms=3.0, mfc="white", mec="#3C4043",
                                    label="Empty street (no pedestrians)")],
                    loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=5.5, frameon=False,
                    handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(w.out, "figures", "leaderboard.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def benchmark_tests_part(w):
    """The benchmark's comparisons across controllers (same episodes, test seeds): every navigation model against the
    blind goal seeker (goal track, McNemar, Holm over the models), and every model with the interface against the
    dynamic-window planner (all four cells: scene-level tests, Holm over the models) and against the privileged policy
    (goal track, McNemar, Holm over the models)."""
    data = Data(["bench", "bench_test", "bench_e2"])
    seeds = {1, 2, 3}
    nav = [(tag, label) for grp, _, _, root, label, tag in LEADERBOARD if grp == "Navigation models"]
    tests = [(tag, pooled_paired(data, "goal_seeker", label, track="goal", seeds=seeds)) for tag, label in nav]
    tests = [(t, d) for t, d in tests if d is not None and d["n"] == 192]
    for (tag, d), ph in zip(tests, holm([d["p"] for _, d in tests])):
        w.macro(f"lb{tag}VsSeeker", signed(d["diff"]))
        w.macro(f"lb{tag}VsSeekerCI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
        w.macro(f"lb{tag}VsSeekerPHolm", p_expr(ph, "Holm"))
        d["holm"] = ph
    if tests:
        w.macro("lbNavCount", words(len(tests)))
        below = sum(d["holm"] < 0.05 and d["diff"] < 0 for _, d in tests)
        w.macro("lbNavBelowSeeker", words(below))
        w.macro("lbNavBelowSeekerCap", words(below).capitalize())
        w.macro("lbNavAboveSeeker", words(sum(d["diff"] > 0 for _, d in tests)))
    pai = [(tag, label) for _, _, interface, root, label, tag in LEADERBOARD if interface == "PAI"
           and label not in ("vlmnav-rule_full",)]
    cmp = {}  # (reference, model tag) -> (paired difference, Holm-adjusted p), for the supplement's table
    for ref, rlabel, track, rtag in (("Dwa", "dwa-route_full", None, "Dwa"), ("Teacher", "rl_teacher", "goal", "Teacher")):
        res = [(tag, pooled_paired(data, rlabel, label, track=track, seeds=seeds)) for tag, label in pai]
        res = [(t, d) for t, d in res if d is not None and d["n"] >= (384 if track is None else 192)]
        for (tag, d), ph in zip(res, holm([d["p"] for _, d in res])):
            w.macro(f"lb{tag}Vs{rtag}", signed(d["diff"]))
            w.macro(f"lb{tag}Vs{rtag}CI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
            w.macro(f"lb{tag}Vs{rtag}PHolm", p_expr(ph, "Holm"))
            d["holm"] = ph
            cmp[(rtag, tag)] = (d, ph)
        if res:
            w.macro(f"lbPaiCount{rtag}", words(len(res)))
            w.macro(f"lbPaiAbove{rtag}", words(sum(d["diff"] > 0 for _, d in res)))
            w.macro(f"lbPaiBelow{rtag}", words(sum(d["holm"] < 0.05 and d["diff"] < 0 for _, d in res)))
            best = max(res, key=lambda r: r[1]["diff"])
            print(f"[benchmark] PAI vs {ref}: {len(res)} models, best {best[0]} {100 * best[1]['diff']:+.1f}, "
                  f"significantly below {sum(d['holm'] < 0.05 and d['diff'] < 0 for _, d in res)}", flush=True)
    # success with personal space (goal reached, never within 0.5 m of anyone; goal track): every model with the
    # interface against the privileged policy (McNemar, Holm over the models), the planner and the students descriptive
    res = [(tag, pooled_paired(data, "rl_teacher", label, outcome=space_success, track="goal", seeds=seeds))
           for tag, label in pai]
    res = [(t, d) for t, d in res if d is not None and d["n"] >= 192]
    for (tag, d), ph in zip(res, holm([d["p"] for _, d in res])):
        w.macro(f"lb{tag}SpaceVsTeacher", signed(d["diff"]))
        w.macro(f"lb{tag}SpaceVsTeacherCI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
        w.macro(f"lb{tag}SpaceVsTeacherPHolm", p_expr(ph, "Holm"))
        d["holm"] = ph
        cmp[("Space", tag)] = (d, ph)
    if res:
        w.macro("lbPaiSpaceBelowTeacher", words(sum(d["holm"] < 0.05 and d["diff"] < 0 for _, d in res)))
        best_tag, best = max(res, key=lambda r: r[1]["diff"])
        name = next(n for _, n, i, _, _, t in LEADERBOARD if t == best_tag)
        w.macro("lbPaiSpaceBestName", name)
        best_label = next(lab for t, lab in pai if t == best_tag)
        k = sum(space_success(e) for s in ("sidewalk", "crossing") for e in data.eps(best_label, s, "goal", seeds))
        n = sum(len(data.eps(best_label, s, "goal", seeds)) for s in ("sidewalk", "crossing"))
        lo, hi = wilson(k, n)
        w.macro("lbPaiSpaceBest", f"{pct(k / n)}\\% [{pct(lo)}, {pct(hi)}]")
        w.macro("lbPaiSpaceBestVsTeacher", f"{signed(best['diff'])} [{signed(best['lo'])}, {signed(best['hi'])}]")
        w.macro("lbPaiSpaceBestVsTeacherPHolm", p_expr(best["holm"], "Holm"))
        print(f"[benchmark] space success vs teacher: best {best_tag} {100 * best['diff']:+.1f}, significantly below "
              f"{sum(d['holm'] < 0.05 and d['diff'] < 0 for _, d in res)} of {len(res)}", flush=True)
    # ORCA with the interface's inputs (plans/plan_orca.md, exploratory): every model with the interface against it on
    # the goal track (McNemar, Holm over the models)
    res = [(tag, pooled_paired(data, "orca_full", label, track="goal", seeds=seeds)) for tag, label in pai]
    res = [(t, d) for t, d in res if d is not None and d["n"] >= 192]
    for (tag, d), ph in zip(res, holm([d["p"] for _, d in res])):
        w.macro(f"lb{tag}VsOrca", signed(d["diff"]))
        w.macro(f"lb{tag}VsOrcaCI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
        w.macro(f"lb{tag}VsOrcaPHolm", p_expr(ph, "Holm"))
        d["holm"] = ph
        cmp[("Orca", tag)] = (d, ph)
    if res:
        w.macro("lbPaiCountOrca", words(len(res)))
        w.macro("lbPaiAboveOrca", words(sum(d["diff"] > 0 and d["holm"] < 0.05 for _, d in res)))
        w.macro("lbPaiBelowOrca", words(sum(d["holm"] < 0.05 and d["diff"] < 0 for _, d in res)))
    # the planner on the goal track alone, where it and the models receive the same goal (on the language track it
    # also keeps its start heading from odometry): McNemar, Holm over the models
    res = [(tag, pooled_paired(data, "dwa-route_full", label, track="goal", seeds=seeds)) for tag, label in pai]
    res = [(t, d) for t, d in res if d is not None and d["n"] >= 192]
    for (tag, d), ph in zip(res, holm([d["p"] for _, d in res])):
        w.macro(f"lb{tag}VsDwaGoal", signed(d["diff"]))
        w.macro(f"lb{tag}VsDwaGoalCI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
        w.macro(f"lb{tag}VsDwaGoalPHolm", p_expr(ph, "Holm"))
        d["holm"] = ph
        cmp[("DwaGoal", tag)] = (d, ph)
    if res:
        w.macro("lbPaiCountDwaGoal", words(len(res)))
        w.macro("lbPaiAboveDwaGoal", words(sum(d["diff"] > 0 for _, d in res)))
        w.macro("lbPaiBelowDwaGoal", words(sum(d["holm"] < 0.05 and d["diff"] < 0 for _, d in res)))
        w.macro("lbPaiNotBelowDwaGoal", words(sum(not (d["holm"] < 0.05 and d["diff"] < 0) for _, d in res)))
    # supplement: every model with the interface against the references on the goal track (one row per model)
    rows = []
    for tag, label in pai:
        if not all((ref, tag) in cmp for ref in ("DwaGoal", "Orca", "Teacher", "Space")):
            continue
        name = next(n for _, n, i, _, _, t in LEADERBOARD if t == tag)
        goal = [e for s in ("sidewalk", "crossing") for e in data.eps(label, s, "goal", seeds)]
        cells = [f"{pct(rate(goal)[0])}"]
        for ref in ("DwaGoal", "Orca", "Teacher", "Space"):
            d, ph = cmp[(ref, tag)]
            cells.append(f"{signed(d['diff'])} \\scriptsize[{signed(d['lo'])}, {signed(d['hi'])}]\\normalsize & {fmt_p(ph)}")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    if len(rows) == len(pai):
        w.table("pai_vs_refs.tex", rows)


SANITY = (("CityWalker", "citywalker", "CityWalker"), ("EgoActor", "egoactor-8b", "EgoActor-8B"),
          ("LightNav", "lightnav-0", "LightNav-0"), ("InternSys", "internvla-n1-s2", "InternVLA-N1 (System 2)"),
          ("Seeker", "goal_seeker", "Blind goal seeker"), ("Straight", "forward", "Walk straight"))


CROWD = (("Teacher", "bench", "rl_teacher", "RL policy, privileged state"),
         ("Lidar", "bench_students", "rl_lidar_student", "RL policy, lidar"),
         ("Depth", "bench_students", "rl_camera_student", "RL policy, depth camera"),
         ("Dwa", "bench_test", "dwa-route_full", "Dynamic-window planner"),
         ("Orca", "bench_test", "orca_full", "ORCA"),
         ("Qwen", "bench_test", f"qwen3.5-27b-vlmnav_{FULL}", "Qwen3.5-27B, PAI"),
         ("Gemma", "bench_test", f"gemma-4-31b-vlmnav_{FULL}", "Gemma~4, PAI"))


def crowd_part(w):
    """A denser crowd than in training (plans/plan_crowd_shift.md; logs/bench_crowd2): every tile's pedestrian budget
    doubled, goal track, test seeds 1-3. Per controller the change from the benchmark's crowd on the same episodes; under
    the doubled crowd, each learned policy against each model with the interface (McNemar, Holm over the pairs)."""
    seeds, setups = {1, 2, 3}, ("sidewalk", "crossing")
    dense = Data(["bench_crowd2"])
    rows, have, drops = [], {}, {}
    for tag, root, label, name in CROWD:
        base_eps = {(s, e["seed"], e["env"]): e for s in setups for e in Data([root]).eps(label, s, "goal", seeds)}
        dense_eps = {(s, e["seed"], e["env"]): e for s in setups for e in dense.eps(label, s, "goal", seeds)}
        keys = sorted(set(base_eps) & set(dense_eps))
        if len(keys) < 192:
            continue
        have[tag] = dense_eps
        drops[tag] = {k: float(dense_eps[k]["outcome"] == "goal_reached") - float(base_eps[k]["outcome"] == "goal_reached")
                      for k in keys}  # (dense minus benchmark crowd, per episode)
        cells = []
        for outcome, short in (("goal_reached", "Succ"), ("pedestrian_collision", "Ped")):
            a = np.array([base_eps[k]["outcome"] == outcome for k in keys], dtype=float)
            b = np.array([dense_eps[k]["outcome"] == outcome for k in keys], dtype=float)
            lo, hi = bootstrap(b - a)
            w.macro(f"crowd{tag}{short}", f"{pct(b.mean())}\\%")
            w.macro(f"crowd{tag}{short}Base", f"{pct(a.mean())}\\%")
            w.macro(f"crowd{tag}{short}Diff", signed(float((b - a).mean())))
            w.macro(f"crowd{tag}{short}DiffCI", f"[{signed(lo)}, {signed(hi)}]")
            cells.append(f"{pct(a.mean())} & {pct(b.mean())} & {signed(float((b - a).mean()))} [{signed(lo)}, {signed(hi)}]"
                         f" & {fmt_p(mcnemar(a.astype(bool), b.astype(bool)))}")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    if len(rows) == len(CROWD):
        w.table("crowd2.tex", rows)
    # exploratory: does the shift cost a learned policy more success than a model? (policy's change minus the model's,
    # paired by episode: the same episodes under both crowds for every controller; bootstrap over episodes)
    for p in ("Teacher", "Lidar", "Depth"):
        for m in ("Qwen", "Gemma"):
            if p not in drops or m not in drops:
                continue
            keys = sorted(set(drops[p]) & set(drops[m]))
            d = np.array([drops[p][k] - drops[m][k] for k in keys])
            lo, hi = bootstrap(d)
            w.macro(f"crowdDrop{p}Vs{m}", signed(float(d.mean())))
            w.macro(f"crowdDrop{p}Vs{m}CI", f"[{signed(lo)}, {signed(hi)}]")
    pairs = [(p, m) for p in ("Teacher", "Lidar", "Depth") for m in ("Qwen", "Gemma") if p in have and m in have]
    if len(pairs) == 6:
        res = []
        for p, m in pairs:
            keys = sorted(set(have[p]) & set(have[m]))
            a = np.array([have[p][k]["outcome"] == "goal_reached" for k in keys])
            b = np.array([have[m][k]["outcome"] == "goal_reached" for k in keys])
            lo, hi = bootstrap(b.astype(float) - a)
            res.append((p, m, float(b.mean() - a.mean()), lo, hi, mcnemar(a, b)))
        for (p, m, d, lo, hi, _), ph in zip(res, holm([r[5] for r in res])):
            w.macro(f"crowd{m}Vs{p}", signed(d))
            w.macro(f"crowd{m}Vs{p}CI", f"[{signed(lo)}, {signed(hi)}]")
            w.macro(f"crowd{m}Vs{p}PHolm", p_expr(ph, "Holm"))
        w.macro("crowdModelAbovePolicy", words(sum(r[2] > 0 for r in res)))
        adjusted = holm([r[5] for r in res])
        above = sum(r[2] < 0 and ph < 0.05 for r, ph in zip(res, adjusted))
        below = sum(r[2] > 0 and ph < 0.05 for r, ph in zip(res, adjusted))
        w.macro("crowdPolicyAboveModel", words(above))
        w.macro("crowdPairs", words(len(res)))
        if above == below == 0:
            phrase = "no learned policy's success differs significantly from either model's"
        else:
            phrase = (f"the learned policies succeed significantly more often in {words(above)} and less often in "
                      f"{words(below)} of the {words(len(res))} policy--model pairs")
        w.macro("crowdPairsPhrase", phrase)


def camera_eye_part(w):
    """CityWalker with a camera at a person's eye height (plans/plan_camera_citywalker.md; logs/bench_camera): against
    the head camera on the same episodes, with pedestrians (the benchmark's runs) and without (the sanity runs)."""
    seeds, setups = {1, 2, 3}, ("sidewalk", "crossing")
    eye = Data(["bench_camera"])
    for tag, base_root, base_label, eye_label in (("With", "bench", "citywalker", "citywalker-eye"),
                                                  ("Without", "bench_nopeople", "citywalker", "citywalker-eye-nopeople")):
        base = {(s, e["seed"], e["env"]): e for s in setups for e in Data([base_root]).eps(base_label, s, "goal", seeds)}
        new_ = {(s, e["seed"], e["env"]): e for s in setups for e in eye.eps(eye_label, s, "goal", seeds)}
        keys = sorted(set(base) & set(new_))
        if len(keys) < 192:
            continue
        for outcome, short in (("goal_reached", "Succ"), ("obstacle_collision", "Struct"), ("roadway", "Road")):
            a = np.array([base[k]["outcome"] == outcome for k in keys])
            b = np.array([new_[k]["outcome"] == outcome for k in keys])
            lo, hi = bootstrap(b.astype(float) - a)
            w.macro(f"cameraEye{tag}{short}", f"{pct(b.mean())}\\%")
            w.macro(f"cameraEye{tag}{short}Base", f"{pct(a.mean())}\\%")
            w.macro(f"cameraEye{tag}{short}Diff", signed(float(b.mean() - a.mean())))
            w.macro(f"cameraEye{tag}{short}DiffCI", f"[{signed(lo)}, {signed(hi)}]")
            w.macro(f"cameraEye{tag}{short}P", p_expr(mcnemar(a, b)))


def citywalker_check_part(w):
    """Supplement: our CityWalker network against the authors' Hugging Face port with the same weights, on identical
    inputs (scripts/bench/citywalker_check.py; logs/bench_checks/citywalker_equivalence.json)."""
    path = os.path.join(LOGS, "bench_checks", "citywalker_equivalence.json")
    if os.path.exists(path):
        rep = json.load(open(path))
        assert not rep["port_missing"] and not rep["port_unexpected"], "the port did not load the weights strictly"
        diff = max(max(t["wp_max_abs_diff"], t["arrive_max_abs_diff"]) for t in rep["trials"])
        w.macro("cityWalkerPortMaxDiff", f"{diff:g}")
        w.macro("cityWalkerPortTrials", str(len(rep["trials"])))


def sanity_part(w):
    """Sanity episodes without pedestrians (plans/plan_sanity_nopeople.md; logs/bench_nopeople): the benchmark's
    goal-track episodes of seeds 1-3 with every pedestrian slot inactive. Per controller the outcome rates (Wilson 95%
    intervals), and each navigation model's success against the blind goal seeker's (McNemar, Holm over the models);
    the tiles, starts and goals are checked to be the benchmark's."""
    data, bench = Data(["bench_nopeople"]), Data(["bench"])
    seeds, setups = {1, 2, 3}, ("sidewalk", "crossing")
    rows, have = [], {}
    for tag, label, name in SANITY:
        eps = [e for s in setups for e in data.eps(label, s, "goal", seeds)]
        if len(eps) < 192:
            continue
        ref = {(e["kind"], e["seed"], e["env"]): e for s in setups for e in bench.eps(label, s, "goal", seeds)}
        if ref:  # (same episodes as the benchmark's runs of this controller)
            same = sum(abs(ref[k]["start_dist"] - e["start_dist"]) < 1e-3 and ref[k]["level"] == e["level"]
                       for e in eps if (k := (e["kind"], e["seed"], e["env"])) in ref)
            print(f"[sanity] {label}: {same} of {len(eps)} episodes match the benchmark's initial conditions", flush=True)
        have[tag] = label
        cells = []
        for outcome, short in (("goal_reached", "Succ"), ("obstacle_collision", "Struct"), ("roadway", "Road"),
                               ("time_out", "TimeOut")):
            r, lo, hi, _ = rate(eps, outcome)
            w.macro(f"sanity{tag}{short}", f"{pct(r)}\\%")
            w.macro(f"sanity{tag}{short}CI", f"[{pct(lo)}, {pct(hi)}]")
            cells.append(f"{pct(r)}{{\\tiny\\,[{pct(lo)},\\,{pct(hi)}]}}")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    if len(rows) < len(SANITY):  # (until every controller has run, the table keeps its placeholder row)
        return
    w.table("sanity.tex", rows)
    nav = [(tag, have[tag]) for tag, _, _ in SANITY[:4] if tag in have]
    if "Seeker" in have and nav:
        res = [(tag, pooled_paired(data, "goal_seeker", label, track="goal", seeds=seeds)) for tag, label in nav]
        below, adjusted = 0, holm([d["p"] for _, d in res])
        w.macro("sanityVsSeekerPHolmAll", "all $p_{\\text{Holm}} < 0.001$" if max(adjusted) < 0.001
                else ", ".join(p_expr(p, "Holm") for p in adjusted))
        for (tag, d), ph in zip(res, adjusted):
            w.macro(f"sanity{tag}VsSeeker", signed(d["diff"]))
            w.macro(f"sanity{tag}VsSeekerCI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
            w.macro(f"sanity{tag}VsSeekerPHolm", p_expr(ph, "Holm"))
            below += d["diff"] < 0 and ph < 0.05
        w.macro("sanityNavCount", words(len(res)))
        w.macro("sanityNavBelowSeeker", words(below))
        w.macro("sanityNavBelowPhrase", f"all {words(len(res))}" if below == len(res)
                else f"{words(below)} of the {words(len(res))}")


def cost_part(w):
    """Supplement: the wall time of a run of 32 episodes (median over the runs of the test seeds), per controller, on the
    hardware of the paper (RTX PRO 6000 GPUs; model servers on one or two GPUs)."""
    import statistics

    groups = (("QwenPai", "bench_test", f"qwen3.5-27b-vlmnav_{FULL}"), ("GemmaPai", "bench_test", f"gemma-4-31b-vlmnav_{FULL}"),
              ("QwenNamed", "bench", "qwen3.5-27b"), ("QwenVlmnav", "bench", "qwen3.5-27b-vlmnav"),
              ("EgoActor", "bench", "egoactor-8b"), ("InternDual", "bench", "internvla-n1-dual"),
              ("RulePai", "bench_test", "vlmnav-rule_full"), ("Dwa", "bench_test", "dwa-route_full"),
              ("Teacher", "bench", "rl_teacher"),
              ("RealismRender", "bench_realism_cl", "qwen3.5-27b-vlmnav_pai04_render"),
              ("RealismTransfer", "bench_realism_cl", "qwen3.5-27b-vlmnav_pai04_transfer-edge"))
    for tag, root, label in groups:
        walls = []
        for path in glob.glob(os.path.join(LOGS, root, label, "*", "metrics.json")):
            wall = json.load(open(path)).get("wall_s")
            if wall:
                walls.append(wall)
        if walls:
            w.macro(f"cost{tag}", f"{statistics.median(walls) / 60:.0f}")


def teaser_part(w, view="r0_t003.5"):
    """Figure 1: the same moment with VLMnav's arrows (clear in the depth image now) and with the interface's arrows
    (clear over the next 2 s given the tracked people, the lidar and the map), from a run with --dump_views."""
    root = os.path.join(LOGS, "bench_views", "sidewalk_s1")
    if not os.path.exists(os.path.join(root, view + ".jpg")):
        return
    from PIL import Image

    plt = _plt()
    fig = plt.figure(figsize=(6.875, 1.62))
    gs = fig.add_gridspec(1, 3, width_ratios=[16 / 9, 16 / 9, 1.0], wspace=0.03, left=0.003, right=0.835, top=0.9,
                          bottom=0.01)
    for k, (name, title) in enumerate(((view + "_plain.jpg", "VLMnav: clear in the depth image now"),
                                        (view + ".jpg", "PAI: clear for the next 2 s"))):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(Image.open(os.path.join(root, name)))
        ax.set_title(title, fontsize=7, pad=2.5)
        ax.axis("off")
    ax = fig.add_subplot(gs[0, 2])
    w.macro("numMethodTstar", f"{_draw_topdown(ax, plt, legend_inside=True):.1f}")
    ax.set_title("PAI from above (Eq. 2)", fontsize=7, pad=2.5)
    fig.savefig(os.path.join(w.out, "figures", "teaser.pdf"), dpi=300)
    plt.close(fig)
    film = os.path.join(LOGS, "bench_film", "final", "gemma_pai_c1r9_side.mp4")
    if os.path.exists(film):  # (the benchmark version: an episode seen from beside the crosswalk, then the same panels)
        import imageio.v2 as iio

        reader = iio.get_reader(film)
        frame = np.asarray(reader.get_data(int(0.45 * reader.count_frames())))
        fig = plt.figure(figsize=(6.875, 1.33))
        gs = fig.add_gridspec(1, 4, width_ratios=[16 / 9, 16 / 9, 16 / 9, 1.0], wspace=0.03, left=0.003, right=0.875,
                              top=0.88, bottom=0.01)
        panels = ((frame, "A \\bench episode (crossing)"),
                  (Image.open(os.path.join(root, view + "_plain.jpg")), "VLMnav: clear in the depth image now"),
                  (Image.open(os.path.join(root, view + ".jpg")), "PAI: clear for the next 2 s"))
        image_axes = []
        for k, (image, title) in enumerate(panels):
            ax = fig.add_subplot(gs[0, k])
            ax.imshow(image)
            ax.axis("off")
            image_axes.append(ax)
        ax = fig.add_subplot(gs[0, 3])
        _draw_topdown(ax, plt, legend_inside=True)
        fig.canvas.draw()  # (the images' drawn extent, so that the titles sit just above them)
        top = max(a.get_position().y1 for a in image_axes) + 0.02
        titles = [title.replace("\\bench", "Sidestep") for _, title in panels] + ["PAI from above (Eq. 2)"]
        for k, title in enumerate(titles):  # (all four at one height, centred on their cells)
            cell = gs[0, k].get_position(fig)
            fig.text(cell.x0 + cell.width / 2, top, title, fontsize=6.5, ha="center", va="bottom")
        fig.savefig(os.path.join(w.out, "figures", "teaser_bench.pdf"), dpi=300)
        plt.close(fig)
    text = json.load(open(os.path.join(root, view + ".json")))["text"][-1]
    w.macro("teaserText", text.split("Arrows: ")[1].split(" The goal")[0].replace(" deg", "$^\\circ$")[:200])


def contact_shift_part(w):
    """Section 5.2: who causes the pedestrian contacts left with the interface (the factorial's corners, both models and
    setups, goal track): per episode, a contact in which the robot closed the gap faster than the person, or one in which
    the person did, paired between plain VLMnav and the full interface; and the share of contacts whose person was in the
    camera's view at the robot's last decision (contacts.py's definitions)."""
    import glob as _glob

    from contacts import decision_times, in_view, last_decision_lag

    cats, seen = {}, defaultdict(list)
    for code in ("000000", "111111"):
        cats[code] = {}
        for m in MODELS:
            for cfg_path in sorted(_glob.glob(os.path.join(LOGS, "bench_fact", f"{m}_f{code}", "*", "config.json"))):
                run = os.path.dirname(cfg_path)
                cfg = json.load(open(cfg_path))
                if cfg.get("track") != "goal" or not os.path.exists(os.path.join(run, "metrics.json")):
                    continue
                times = decision_times(run, cfg)
                for line in open(os.path.join(run, "episodes.jsonl")):
                    e = json.loads(line)
                    cat = "none"
                    if e["outcome"] == "pedestrian_collision" and "contact" in e:
                        c = e["contact"]
                        cat = "robot" if c["robot_approach"] > c["ped_approach"] else "person"
                        seen[code].append(in_view(c["track"], last_decision_lag(e, times, 1.0)))
                    cats[code][(m, cfg["setup"], e["seed"], e["env"])] = cat
    keys = sorted(set(cats["000000"]) & set(cats["111111"]))
    if not keys:
        return
    for cat, tag in (("robot", "Robot"), ("person", "Person")):
        for who, sub in (("", keys), ("Qwen", [k for k in keys if k[0] == "qwen3.5-27b-vlmnav"]),
                         ("Gemma", [k for k in keys if k[0] == "gemma-4-31b-vlmnav"])):
            a = np.array([cats["000000"][k] == cat for k in sub], float)
            b = np.array([cats["111111"][k] == cat for k in sub], float)
            lo, hi = cluster_bootstrap(b - a, [k[1:] for k in sub])  # (both models play each episode)
            w.macro(f"contact{tag}{who}Plain", f"{pct(a.mean())}\\%")
            w.macro(f"contact{tag}{who}Full", f"{pct(b.mean())}\\%")
            w.macro(f"contact{tag}{who}Diff", signed((b - a).mean()))
            w.macro(f"contact{tag}{who}DiffCI", f"[{signed(lo)}, {signed(hi)}]")
    for code, tag in (("000000", "Plain"), ("111111", "Full")):
        k, n = sum(seen[code]), len(seen[code])
        lo, hi = wilson(k, n)
        w.macro(f"contactInView{tag}", f"{pct(k / max(n, 1))}\\%")
        w.macro(f"contactInView{tag}CI", f"[{pct(lo)}, {pct(hi)}]")
    from scipy.stats import fisher_exact

    (k1, n1), (k2, n2) = ((sum(seen[c]), len(seen[c])) for c in ("000000", "111111"))
    w.macro("contactInViewP", p_expr(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]))
    w.macro("contactEpisodes", str(len(keys)))


def social_part(w):
    """Section 5.2 and supplement: closeness short of contact. Per episode, the share of its time the robot spends within
    0.5 m of a person (footprint to body; logged by the tracker as near_time) and its closest approach (min_ped_gap),
    plain VLMnav against the full interface on the same test episodes (both tracks), for both models and the fixed rule;
    and the required gap g = 0.8 m against 0.6 m (sensitivity runs, goal track)."""
    data = Data(["bench", "bench_test", "bench_fact"])
    share = near_share
    rows = []
    for short, who, full_label, name in (
            ("Qwen", "qwen3.5-27b-vlmnav", f"qwen3.5-27b-vlmnav_{FULL}", "Qwen3.5-27B"),
            ("Gemma", "gemma-4-31b-vlmnav", f"gemma-4-31b-vlmnav_{FULL}", "Gemma~4 31B"),
            ("Rule", "vlmnav_rule", "vlmnav-rule_full", "Fixed rule")):
        a, b, scenes = [], [], []
        for setup in ("sidewalk", "crossing"):
            for track in ("goal", "language"):
                base = who if short == "Rule" else plain_label(data, who, setup, track, {1, 2, 3})
                ia = {(e["seed"], e["env"]): e for e in data.eps(base, setup, track, {1, 2, 3})}
                ib = {(e["seed"], e["env"]): e for e in data.eps(full_label, setup, track, {1, 2, 3})}
                for k in sorted(set(ia) & set(ib)):
                    a.append(ia[k])
                    b.append(ib[k])
                    scenes.append((setup,) + k)
        if not a:
            continue
        sa, sb = np.array([share(e) for e in a]), np.array([share(e) for e in b])
        ga, gb = (np.array([min(e["min_ped_gap"], 10.0) for e in x]) for x in (a, b))
        lo, hi = cluster_bootstrap(sb - sa, scenes)
        w.macro(f"socialShare{short}Plain", f"{pct(sa.mean())}\\%")
        w.macro(f"socialShare{short}Full", f"{pct(sb.mean())}\\%")
        w.macro(f"socialShare{short}Diff", signed((sb - sa).mean(), 1))
        w.macro(f"socialShare{short}DiffCI", f"[{signed(lo, 1)}, {signed(hi, 1)}]")
        w.macro(f"socialGap{short}Plain", f"{np.median(ga):.2f}")
        w.macro(f"socialGap{short}Full", f"{np.median(gb):.2f}")
        groups = defaultdict(list)  # (the change of the median closest approach, scene-cluster bootstrap)
        for i_, c_ in enumerate(scenes):
            groups[c_].append(i_)
        members = list(groups.values())
        rng = np.random.default_rng(0)
        meds = []
        for _ in range(4000):
            idx = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
            meds.append(np.median(gb[idx]) - np.median(ga[idx]))
        mlo, mhi = np.percentile(meds, [2.5, 97.5])
        w.macro(f"socialGap{short}Diff", f"{np.median(gb) - np.median(ga):+.2f}".replace("-", "$-$"))
        w.macro(f"socialGap{short}DiffCI", f"[{mlo:+.2f}, {mhi:+.2f}]".replace("-", "$-$"))
        rows.append(f"{name} & {pct(sa.mean(), 1)} $\\rightarrow$ {pct(sb.mean(), 1)} & {signed((sb - sa).mean(), 1)} "
                    f"\\scriptsize[{signed(lo, 1)}, {signed(hi, 1)}]\\normalsize & {np.median(ga):.2f} $\\rightarrow$ "
                    f"{np.median(gb):.2f} & {pct(np.mean(ga < 0.5))} $\\rightarrow$ {pct(np.mean(gb < 0.5))} \\\\")
    w.table("social.tex", rows)
    # with the same interface: each model against the fixed rule on the same test episodes
    for short, label in (("Qwen", f"qwen3.5-27b-vlmnav_{FULL}"), ("Gemma", f"gemma-4-31b-vlmnav_{FULL}")):
        s = pooled_share(data, "vlmnav-rule_full", label, {1, 2, 3})
        if s is not None:
            w.macro(f"socialShare{short}VsRule", signed(s["diff"], 1))
            w.macro(f"socialShare{short}VsRuleCI", f"[{signed(s['lo'], 1)}, {signed(s['hi'], 1)}]")
    # the required gap: g = 0.8 m against the default 0.6 m (full interface, goal track, setups pooled)
    sens = Data(["bench_fact", "bench_sens"])
    for m, short in zip(MODELS, ("Qwen", "Gemma")):
        a, b = [], []
        for setup in ("sidewalk", "crossing"):
            ia = {(e["seed"], e["env"]): e for e in sens.eps(f"{m}_f111111", setup, "goal")}
            ib = {(e["seed"], e["env"]): e for e in sens.eps(f"{m}_full-g08", setup, "goal")}
            for k in sorted(set(ia) & set(ib)):
                a.append(ia[k])
                b.append(ib[k])
        if len(b) >= 150:
            d = np.array([share(y) - share(x) for x, y in zip(a, b)])
            lo, hi = bootstrap(d)
            w.macro(f"socialShareGeight{short}Diff", signed(d.mean(), 1))
            w.macro(f"socialShareGeight{short}DiffCI", f"[{signed(lo, 1)}, {signed(hi, 1)}]")


def by_kind_part(w):
    """Supplement: success of plain VLMnav and of the full interface by tile type and by difficulty level (the factorial's
    corners, both models, goal track; paired by episode)."""
    eps = {}
    for code in ("000000", "111111"):
        rows = [r for r in factorial_rows("goal") if r["bits"] == tuple(int(c) for c in code)]
        if not rows:
            return
        eps[code] = {r["scenario"]: r for r in rows}
    meta = {}  # scenario -> (kind, level), from the episode records
    for m in MODELS:
        for (label, setup, track, frames), es in _FACT_CACHE[os.path.join(LOGS, "bench_fact")].items():
            if label == f"{m}_f111111" and track == "goal":
                for e in es:
                    meta[(m, setup, e["seed"], e["env"])] = (e.get("kind"), e.get("level"))
    keys = sorted(set(eps["000000"]) & set(eps["111111"]) & set(meta), key=str)
    names = {"sidewalk": "Open sidewalk", "scaffold": "Sidewalk shed", "construction": "Construction zone",
             "bottleneck": "Doorway", "crosswalk": "Crosswalk", "plaza": "Plaza"}
    groups = [(names[k], [s for s in keys if meta[s][0] == k]) for k in names]
    groups += [(f"Levels {a}--{b}", [s for s in keys if a <= (meta[s][1] or 0) <= b]) for a, b in ((1, 3), (4, 6), (7, 8),
                                                                                                   (9, 10))]
    rows = []
    tags = {"Levels 1--3": "LevelLow", "Levels 9--10": "LevelHigh", "Construction zone": "Construction",
            "Doorway": "Doorway"}
    for name, sel in groups:
        if not sel:
            continue
        a = np.array([eps["000000"][s]["outcome"] == "goal_reached" for s in sel], float)
        b = np.array([eps["111111"][s]["outcome"] == "goal_reached" for s in sel], float)
        if name in tags:
            w.macro(f"byKind{tags[name]}Lift", signed((b - a).mean()))
            w.macro(f"byKind{tags[name]}Full", f"{pct(b.mean())}\\%")
        pa = np.array([eps["000000"][s]["outcome"] == "pedestrian_collision" for s in sel], float)
        pb = np.array([eps["111111"][s]["outcome"] == "pedestrian_collision" for s in sel], float)
        lo, hi = bootstrap(b - a)
        rows.append(f"{name} & {len(sel)} & {pct(a.mean())} $\\rightarrow$ {pct(b.mean())} & {signed((b - a).mean())} "
                    f"[{signed(lo)}, {signed(hi)}] & {pct(pa.mean())} $\\rightarrow$ {pct(pb.mean())} \\\\")
    w.table("by_kind.tex", rows[:len(names)] + ["\\midrule"] + rows[len(names):])
    # does the gain grow with difficulty? each episode's lift averaged over the two models, regressed on its level;
    # bootstrap over episodes
    by_ep = defaultdict(list)
    for s_ in keys:
        if meta[s_][1]:
            by_ep[(EPISODE(s_), meta[s_][1])].append(float(eps["111111"][s_]["outcome"] == "goal_reached")
                                                     - float(eps["000000"][s_]["outcome"] == "goal_reached"))
    lv = np.array([k[1] for k in by_ep], float)
    lift = np.array([np.mean(v) for v in by_ep.values()])
    slope = np.polyfit(lv, lift, 1)[0]
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(4000):
        i = rng.integers(0, len(lv), len(lv))
        boots.append(np.polyfit(lv[i], lift[i], 1)[0])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    w.macro("byKindSlope", signed(slope, 1))
    w.macro("byKindSlopeCI", f"[{signed(lo, 1)}, {signed(hi, 1)}]")
    # construction zones: plain VLMnav, the interface (per model), and the privileged policy and the rule with it
    for m, short in zip(MODELS, ("Qwen", "Gemma")):
        sel = [s_ for s_ in keys if meta[s_][0] == "construction" and s_[0] == m]
        if sel:
            w.macro(f"byKindConstructionFull{short}",
                    f"{pct(np.mean([eps['111111'][s_]['outcome'] == 'goal_reached' for s_ in sel]))}\\%")
    sel = [s_ for s_ in keys if meta[s_][0] == "construction"]
    plain_wins = [eps["000000"][s_]["outcome"] == "goal_reached" for s_ in sel]
    w.macro("byKindConstructionPlain", f"{pct(np.mean(plain_wins))}\\%")
    ref = Data(["bench", "bench_test"])
    for label, tag in (("rl_teacher", "Teacher"), ("vlmnav-rule_full", "Rule")):
        es = [e for e in ref.eps(label, "sidewalk", "goal", {1, 2, 3}) if e.get("kind") == "construction"]
        if es:
            w.macro(f"byKindConstruction{tag}", f"{pct(np.mean([e['outcome'] == 'goal_reached' for e in es]))}\\%")


def think_part(w):
    """Section 5.1: the reasoning probe (think_probe.py) on the decisions of the plain VLMnav runs with dumped views
    (figviews' plain run and thinkviews; logs/bench_think, the 65-decision pilot in logs/bench_think_pilot): how often
    the arrow chosen leads into a forecast conflict, online, offline without and with reasoning, and at random; and the
    closed-loop latency of reasoning from the abandoned development run with the thinking mode (32 robots per server)."""
    import glob as _glob

    lat = [json.loads(line).get("latency_s") for f in _glob.glob(os.path.join(
        LOGS, "bench_failed_v17", "dev_think_partial", "qwen3.5-27b-vlmnav_avoid-think", "*", "decisions.jsonl"))
        for line in open(f)]
    lat = [x for x in lat if x is not None]
    if lat:
        w.macro("thinkClosedLoopMedianS", f"{np.median(lat):.0f}")
        w.macro("thinkClosedLoopN", str(len(lat)))
    path = os.path.join(LOGS, "bench_think", "summary.json")
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    w.macro("thinkDecisions", str(s["decisions"]))
    for key, tag in (("online", "Online"), ("nothink", "Nothink"), ("think", "Think")):
        w.macro(f"thinkConflict{tag}", f"{pct(s[key]['conflict'])}\\%")
        w.macro(f"thinkConflict{tag}CI", f"[{pct(s[key]['lo'])}, {pct(s[key]['hi'])}]")
        w.macro(f"thinkStop{tag}", f"{pct(s[key]['stop'])}\\%")
        if s[key].get("conflict_given_arrow") is not None:
            w.macro(f"thinkGivenArrow{tag}", f"{pct(s[key]['conflict_given_arrow'])}\\%")
            w.macro(f"thinkRandomGivenArrow{tag}", f"{pct(s[key]['random_given_arrow'])}\\%")
    w.macro("thinkConflictRandom", f"{pct(s['random']['conflict'])}\\%")
    # a goal-directed reference: the fixed rule's arrow (drawn, nearest the goal's bearing) on the same decisions
    probe = os.path.join(LOGS, "bench_think", "probe.json")
    if os.path.exists(probe):
        from scipy import stats as _stats

        ang, goals, hits = [-40, -30, -20, -10, 0, 10, 20, 30, 40], {}, []
        model, rand = {"nothink": [], "think": []}, []
        for it in json.load(open(probe)):
            run = it["run"] if os.path.isabs(it["run"]) else os.path.join(REPO, it["run"])
            if run not in goals:
                goals[run] = {(d["env"], round(d["t"], 1)): d.get("goal_b") for d in map(json.loads, open(
                    os.path.join(run, "decisions.jsonl")))}
            g = goals[run].get((it["env"], round(it["t"], 1)))
            if g is None:
                continue
            bearing = math.degrees(math.atan2(g[1], g[0]))
            opt = min(it["drawn"], key=lambda o: abs(ang[it["drawn"][o]] - bearing))
            hits.append(bool(it["bad"][opt]))
            rand.append(float(np.mean([it["bad"][o] for o in it["drawn"]])))  # (a random drawn arrow's chance)
            for key in model:  # (a stop is not a conflict)
                ans = it.get(key)
                model[key].append(bool(it["bad"].get(ans, False)) if ans not in (None, "0") else False)
        if hits:
            w.macro("thinkConflictRule", f"{pct(np.mean(hits))}\\%")
            for key, tag in (("nothink", "Nothink"), ("think", "Think")):
                x = np.array(model[key])
                d = x.astype(float) - np.array(rand)  # (the model against a random drawn arrow, per decision)
                se = d.std(ddof=1) / np.sqrt(len(d))
                t_ = _stats.t.ppf(0.975, len(d) - 1)
                w.macro(f"thinkVsRandom{tag}", signed(d.mean()))
                w.macro(f"thinkVsRandom{tag}CI", f"[{signed(d.mean() - t_ * se)}, {signed(d.mean() + t_ * se)}]")
                w.macro(f"thinkVsRandom{tag}P", p_expr(_stats.ttest_1samp(d, 0.0).pvalue))
                w.macro(f"thinkVsRule{tag}P", p_expr(mcnemar(np.array(hits), x)))  # (against the rule's arrow)
    w.macro("thinkP", p_digits(s["p_think_vs_nothink"]))
    w.macro("thinkMedianS", f"{s['think']['median_s']:.0f}")
    w.macro("thinkNothinkMedianS", f"{s['nothink']['median_s']:.1f}")
    rows = []
    for key, name in (("online", "Online (the run's own choice)"), ("nothink", "Offline, without reasoning"),
                      ("think", "Offline, with reasoning")):
        r = s[key]
        lat = f"{r['median_s']:.1f}" if "median_s" in r else "--"
        rows.append(f"{name} & {pct(r['conflict'])} \\scriptsize[{pct(r['lo'])}, {pct(r['hi'])}] & {pct(r['blocked'])} & "
                    f"{pct(r['arrow'])} & {pct(r['stop'])} & {lat} \\\\")
    rows.append(f"Random drawn arrow & {pct(s['random']['conflict'])} & {pct(s['random']['blocked'])} & 100 & 0 & -- \\\\")
    w.table("think.tex", rows)


def balanced_accuracy(ok, truth, labels, boots=2000):
    """Mean recall over the classes present, with a 95% bootstrap interval over views."""
    truth = np.array([labels.index(t) for t in truth])

    def bal(idx):
        return np.mean([ok[idx][truth[idx] == c].mean() for c in range(len(labels)) if (truth[idx] == c).any()])

    rng = np.random.default_rng(0)
    lo, hi = np.percentile([bal(rng.integers(0, len(ok), len(ok))) for _ in range(boots)], [2.5, 97.5])
    return bal(np.arange(len(ok))), lo, hi


def perceive_part(w):
    """Section 5.1: the perception probe (perception_probe.py) on the views of the plain VLMnav runs: does the model
    say on which side the nearest person within 5 m is (or that nobody is), and which way that person walks? Accuracy
    with a Wilson interval; for the walking direction also the balanced accuracy (mean recall over the four classes,
    chance 25%) with a bootstrap interval over views."""
    rows = []
    for short, name, sub in (("Qwen", "Qwen3.5-27B", "qwen3.5-27b"), ("Gemma", "Gemma~4 31B", "gemma-4-31b")):
        path = os.path.join(LOGS, "bench_perceive", sub, "probe.json")
        if not os.path.exists(path):
            continue
        items = json.load(open(path))
        cells = []
        for key, gt, labels in (("where", "side", ("left", "ahead", "right", "none")),
                                ("motion", "motion", ("toward", "away", "across", "standing"))):
            sel = [it for it in items if it[gt] is not None]
            ok = np.array([it.get(f"{key}_answer") == it[gt] for it in sel], dtype=float)
            truth = np.array([labels.index(it[gt]) for it in sel])
            lo, hi = wilson(int(ok.sum()), len(ok))
            rng = np.random.default_rng(0)

            def balanced(idx):
                return np.mean([ok[idx][truth[idx] == c].mean() for c in range(len(labels)) if (truth[idx] == c).any()])

            bal = balanced(np.arange(len(ok)))
            boots = [balanced(rng.integers(0, len(ok), len(ok))) for _ in range(2000)]
            blo, bhi = np.percentile(boots, [2.5, 97.5])
            tag = "Where" if key == "where" else "Motion"
            w.macro(f"perceive{tag}{short}", f"{pct(ok.mean())}\\%")
            w.macro(f"perceive{tag}{short}CI", f"[{pct(lo)}, {pct(hi)}]")
            w.macro(f"perceive{tag}Bal{short}", f"{pct(bal)}\\%")
            w.macro(f"perceive{tag}Bal{short}CI", f"[{pct(blo)}, {pct(bhi)}]")
            w.macro(f"perceive{tag}N", str(len(sel)))
            if key == "motion":
                cells.append(f"{pct(ok.mean())} \\scriptsize[{pct(lo)}, {pct(hi)}]\\normalsize & {pct(bal)}")
            for c, lab in enumerate(labels):  # (recall per class)
                w.macro(f"perceive{tag}{lab.capitalize()}{short}", f"{pct(ok[truth == c].mean())}\\%" if (truth == c).any()
                        else "--")
        seen = [it for it in items if it["side"] != "none"]
        found = np.mean([it.get("where_answer") not in (None, "none") for it in seen])
        w.macro(f"perceiveFound{short}", f"{pct(found)}\\%")
        side = np.array([it.get("where_answer") == it["side"] for it in seen], float)  # (the right side of three)
        lo, hi = wilson(int(side.sum()), len(side))
        w.macro(f"perceiveSide{short}", f"{pct(side.mean())}\\%")
        w.macro(f"perceiveSide{short}CI", f"[{pct(lo)}, {pct(hi)}]")
        w.macro("perceiveSideN", str(len(side)))
        bal, blo, bhi = balanced_accuracy(side, [it["side"] for it in seen], ("left", "ahead", "right"))
        w.macro(f"perceiveSideBal{short}", f"{pct(bal)}\\%")
        w.macro(f"perceiveSideBal{short}CI", f"[{pct(blo)}, {pct(bhi)}]")
        cells.insert(0, f"{pct(side.mean())} \\scriptsize[{pct(lo)}, {pct(hi)}]\\normalsize & {pct(bal)}")
        empty = [it for it in items if it["side"] == "none"]  # (nobody within 5 m in view: a person reported anyway?)
        if empty:
            k_false = sum(it.get("where_answer") not in (None, "none") for it in empty)
            lo, hi = wilson(k_false, len(empty))
            w.macro(f"perceiveFalse{short}", f"{pct(k_false / len(empty))}\\%")
            w.macro(f"perceiveFalse{short}CI", f"[{pct(lo)}, {pct(hi)}]")
            w.macro("perceiveEmptyN", str(len(empty)))
            cells.append(f"{pct(found)} & {pct(k_false / len(empty))}")
        else:
            cells.append(f"{pct(found)} & --")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    if rows:
        w.table("perceive.tex", rows)
    # the last view before each pedestrian contact of those runs: are the people the robot walks into seen?
    for short, sub in (("Qwen", "qwen3.5-27b-precontact"), ("Gemma", "gemma-4-31b-precontact")):
        path = os.path.join(LOGS, "bench_perceive", sub, "probe.json")
        if not os.path.exists(path):
            continue
        every = json.load(open(path))
        items = [it for it in every if it["side"] != "none"]
        if not items:
            continue
        found = np.array([it.get("where_answer") not in (None, "none") for it in items], float)
        lo, hi = wilson(int(found.sum()), len(found))
        w.macro(f"perceivePreFound{short}", f"{pct(found.mean())}\\%")
        w.macro(f"perceivePreFound{short}CI", f"[{pct(lo)}, {pct(hi)}]")
        w.macro("perceivePreN", str(len(items)))  # (views with someone within 5 m in view)
        w.macro("perceivePreAll", str(len(every)))  # (all pre-contact views, one per contact)
        side = np.array([it.get("where_answer") == it["side"] for it in items], float)
        lo, hi = wilson(int(side.sum()), len(side))
        w.macro(f"perceivePreSide{short}", f"{pct(side.mean())}\\%")
        w.macro(f"perceivePreSide{short}CI", f"[{pct(lo)}, {pct(hi)}]")
        bal, blo, bhi = balanced_accuracy(side, [it["side"] for it in items], ("left", "ahead", "right"))
        w.macro(f"perceivePreSideBal{short}", f"{pct(bal)}\\%")
        w.macro(f"perceivePreSideBal{short}CI", f"[{pct(blo)}, {pct(bhi)}]")
        sel = [it for it in items if it["motion"] is not None]
        labels = ("toward", "away", "across", "standing")
        ok = np.array([it.get("motion_answer") == it["motion"] for it in sel], float)
        truth = np.array([labels.index(it["motion"]) for it in sel])
        rng = np.random.default_rng(0)

        def bal(idx):
            return np.mean([ok[idx][truth[idx] == c].mean() for c in range(4) if (truth[idx] == c).any()])

        boots = [bal(rng.integers(0, len(ok), len(ok))) for _ in range(2000)]
        w.macro(f"perceivePreMotionBal{short}", f"{pct(bal(np.arange(len(ok))))}\\%")
        lo_b, hi_b = np.percentile(boots, [2.5, 97.5])
        w.macro(f"perceivePreMotionBal{short}CI", f"[{pct(lo_b)}, {pct(hi_b)}]")


def qualitative_part(w):
    """Supplement figure: one episode (Qwen3.5-27B, Sidewalk goal, seed 1) with plain VLMnav, which walks into a person it
    sees, and with the interface, which gets past; the views at plain VLMnav's last four decisions before the contact
    and the interface's views at the same times (runs with --dump_views under logs/bench_views2)."""
    base = os.path.join(LOGS, "bench_views2")
    runs = {k: os.path.join(base, f"qwen3.5-27b-vlmnav_fig{k}", "sidewalk-goal-s1") for k in ("plain", "full")}
    if not all(os.path.exists(os.path.join(r, "episodes.jsonl")) for r in runs.values()):
        return
    from PIL import Image

    eps = {k: {e["env"]: e for e in map(json.loads, open(os.path.join(r, "episodes.jsonl")))} for k, r in runs.items()}

    def views(run, env):
        out = {}
        for f in os.listdir(os.path.join(runs[run], "views")):
            if f.startswith(f"r{env}_t") and f.endswith(".jpg") and not f.endswith("_plain.jpg"):
                out[float(f[len(f"r{env}_t"):-4])] = os.path.join(runs[run], "views", f)
        return out

    pick = None
    for env in sorted(eps["plain"]):
        a, b = eps["plain"][env], eps["full"].get(env)
        c = a.get("contact") or {}
        if a["outcome"] != "pedestrian_collision" or not b or b["outcome"] != "goal_reached" or a["time"] < 4:
            continue
        if c.get("robot_approach", 0) <= c.get("ped_approach", 0):  # (the typical failure: the robot closes the gap)
            continue
        seen = [abs(bear) < 40 for t, bear, _ in c.get("track", []) if 0.9 <= t <= 1.1]
        if not (seen and seen[0]):  # (the person is in view a second before the contact)
            continue
        pv, fv = views("plain", env), views("full", env)
        times = [t for t in sorted(pv) if t < a["time"]][-4:]
        if len(times) == 4 and fv:
            pick = (env, a, times, pv, fv)
            break
    if pick is None:
        return
    env, a, times, pv, fv = pick
    plt = _plt()
    fig, axes = plt.subplots(2, 4, figsize=(6.875, 2.05), gridspec_kw={"wspace": 0.02, "hspace": 0.08})
    for col, t in enumerate(times):
        tf = min(fv, key=lambda u: abs(u - t))
        for row, path in enumerate((pv[t], fv[tf])):
            ax = axes[row, col]
            ax.imshow(Image.open(path))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[0, col].set_title(f"t = {t:.1f} s" + (f"  (contact at {a['time']:.1f} s)" if col == 3 else ""), fontsize=6.5,
                               pad=2)
    axes[0, 0].set_ylabel("VLMnav", fontsize=7)
    axes[1, 0].set_ylabel("PAI", fontsize=7)
    fig.subplots_adjust(left=0.025, right=0.998, top=0.92, bottom=0.01)
    fig.savefig(os.path.join(w.out, "figures", "qualitative.pdf"), dpi=300)
    plt.close(fig)
    w.macro("qualEnv", str(env))
    w.macro("qualContact", f"{a['time']:.1f}")
    w.macro("qualFullTime", f"{eps['full'][env]['time']:.1f}")


def teacher_part(w):
    """Test-set ablations of the privileged policy (goal track): people observed only within the camera's field of
    view, and each command held for 1 s; and plain VLMnav re-planning every 0.5 s (against its same-server replicate)."""
    ref, abl = Data(["bench"]), Data(["bench_teacher"])
    seeds = {1, 2, 3}
    for label, tag in (("rl_teacher_fov90", "Fov"), ("rl_teacher_hold1", "Hold")):
        for setup in ("sidewalk", "crossing"):
            a, b = ref.eps("rl_teacher", setup, "goal", seeds), abl.eps(label, setup, "goal", seeds)
            if not b:
                continue
            S = setup.capitalize()
            w.macro(f"teacher{tag}{S}Succ", f"{pct(rate(b)[0])}\\%")
            w.macro(f"teacher{tag}{S}Ped", f"{pct(rate(b, 'pedestrian_collision')[0])}\\%")
            w.macro(f"teacherRef{S}Ped", f"{pct(rate(a, 'pedestrian_collision')[0])}\\%")
            q = paired(a, b)
            w.macro(f"teacher{tag}{S}SuccDiff", signed(q["diff"]))
            w.macro(f"teacher{tag}{S}SuccDiffCI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")
            q = paired(a, b, "pedestrian_collision")
            w.macro(f"teacher{tag}{S}PedDiff", signed(q["diff"]))
            w.macro(f"teacher{tag}{S}PedDiffCI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")
            w.macro(f"teacher{tag}{S}Struct", f"{pct(rate(b, 'obstacle_collision')[0])}\\%")
    rep, plan = Data(["bench_contacts"]), Data(["bench_plan"])
    diffs = []
    for track in ("goal", "language"):
        a, b = rep.eps("qwen3.5-27b-vlmnav", "sidewalk", track, seeds), plan.eps("qwen3.5-27b-vlmnav_p0.5", "sidewalk",
                                                                               track, seeds)
        if a and b:
            diffs.append(paired(a, b))
    if diffs:
        w.macro("testRateHalfQwen", " and ".join(signed(d["diff"]) for d in diffs))


def rule_part(w):
    """Section 5.4: each model with the interface against the fixed rule with the same interface, per cell (Holm over
    the 8 comparisons) and pooled over cells (paired episodes; all test seeds available, 1-6); and the rule's own gain
    from the interface."""
    data = Data(["bench", "bench_test", "bench_seeds"])
    gaps, ps, pooled = [], [], {}
    for m, short in (("qwen3.5-27b-vlmnav", "Qwen"), ("gemma-4-31b-vlmnav", "Gemma")):
        diffs_all, peds_all, scenes = [], [], []
        for setup in ("sidewalk", "crossing"):
            for track in ("goal", "language"):
                rule, full = data.eps("vlmnav-rule_full", setup, track), data.eps(f"{m}_{FULL}", setup, track)
                p = paired(rule, full)
                gaps.append(p["diff"])
                ps.append(p["p"])
                ia = {(e["seed"], e["env"]): e for e in rule}
                ib = {(e["seed"], e["env"]): e for e in full}
                for k in sorted(set(ia) & set(ib)):
                    diffs_all.append(float(ib[k]["outcome"] == "goal_reached") - float(ia[k]["outcome"] == "goal_reached"))
                    peds_all.append(float(ib[k]["outcome"] == "pedestrian_collision")
                                    - float(ia[k]["outcome"] == "pedestrian_collision"))
                    scenes.append((setup,) + k)
        dp = np.array(peds_all)
        groups = defaultdict(list)  # (scenes resampled whole: the goal and language tracks share each scene)
        for i_, c_ in enumerate(scenes):
            groups[c_].append(i_)
        members = list(groups.values())
        boot = np.random.default_rng(0).integers(0, len(members), size=(10000, len(members)))
        for name, arr in (("Succ", np.array(diffs_all)), ("Ped", dp)):  # (the plan's equivalence test, +-10 points)
            sums = np.array([arr[g].sum() for g in members])
            counts = np.array([len(g) for g in members], float)
            means = sums[boot].sum(axis=1) / counts[boot].sum(axis=1)
            lo90, hi90 = np.percentile(means, [5, 95])
            w.macro(f"ruleTost{name}{short}CI", f"[{signed(lo90, 1)}, {signed(hi90, 1)}]")
            w.macro(f"ruleTost{name}{short}", "equivalent" if -0.10 < lo90 and hi90 < 0.10 else "not shown")
            w.macro(f"ruleTostFive{name}{short}", "equivalent" if -0.05 < lo90 and hi90 < 0.05 else "not shown")
        plo, phi = cluster_bootstrap(dp, scenes)
        w.macro(f"rulePed{short}", signed(dp.mean(), 1))
        w.macro(f"rulePed{short}CI", f"[{signed(plo)}, {signed(phi)}]")
        d = np.array(diffs_all)
        lo, hi = cluster_bootstrap(d, scenes)
        pooled[short] = (d.mean(), lo, hi, len(d))
        w.macro(f"rulePooled{short}", signed(d.mean()))
        w.macro(f"rulePooled{short}CI", f"[{signed(lo)}, {signed(hi)}]")
        w.macro(f"rulePooled{short}N", f"{len(d)}")
        w.macro(f"rulePooled{short}Abs", pct(abs(d.mean())))  # (unsigned, for "within ... points")
    w.macro("ruleMinP", p_digits(min(holm(ps))))
    rule_eps = sum((data.eps("vlmnav-rule_full", s_, t) for s_ in ("sidewalk", "crossing")
                    for t in ("goal", "language")), [])
    if rule_eps:  # (the rule's own pedestrian contact rate, against which the equivalence margin is judged)
        w.macro("ruleFullPedRate", f"{pct(rate(rule_eps, 'pedestrian_collision')[0])}\\%")
    vs = Data(["bench", "bench_fact", "bench_anticip", "bench_test"])  # (the models' own avoidance, against the rule)
    for m, short in (("qwen3.5-27b-vlmnav", "Qwen"), ("gemma-4-31b-vlmnav", "Gemma")):
        for rule_label, model_label, tag in (("vlmnav_rule", f"{m}_f000000", "Plain"),
                                             ("vlmnav-rule_full-static", f"{m}_full-static", "Static"),
                                             ("vlmnav-rule_full", f"{m}_f111111", "Full")):
            for o, ot in (("goal_reached", "Succ"), ("pedestrian_collision", "Ped")):
                d = pooled_paired(vs, rule_label, model_label, o, seeds={1, 2, 3})
                if d is not None and d["n"] >= 150:
                    w.macro(f"ruleVs{tag}{short}{ot}", signed(d["diff"]))
                    w.macro(f"ruleVs{tag}{short}{ot}CI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
        # how much the forecast changes the models' pedestrian-contact gap to the rule: per episode, (model - rule) with
        # the full interface minus (model - rule) with plain VLMnav (goal track, the same-server runs above)
        for full, tag in ((f"{m}_f111111", ""), (f"{m}_{FULL}", "Main")):  # (with each run of the full interface)
            for base_m, base_r, btag in ((f"{m}_f000000", "vlmnav_rule", ""),  # (from plain VLMnav, or from the
                                         (f"{m}_full-static", "vlmnav-rule_full-static", "Static")):  # static people)
                dd = []
                for setup in ("sidewalk", "crossing"):
                    g = {lab: {(e["seed"], e["env"]): float(e["outcome"] == "pedestrian_collision")
                               for e in vs.eps(lab, setup, "goal", {1, 2, 3})}
                         for lab in (base_r, base_m, "vlmnav-rule_full", full)}
                    for k in sorted(set.intersection(*(set(v) for v in g.values()))):
                        dd.append((g[full][k] - g["vlmnav-rule_full"][k]) - (g[base_m][k] - g[base_r][k]))
                if len(dd) >= 150:
                    from scipy import stats as _stats

                    dd = np.array(dd)
                    lo, hi = bootstrap(dd)
                    w.macro(f"ruleGapChange{btag}{tag}{short}", signed(dd.mean(), 1))
                    w.macro(f"ruleGapChange{btag}{tag}{short}CI", f"[{signed(lo, 1)}, {signed(hi, 1)}]")
                    w.macro(f"ruleGapChange{btag}{tag}{short}P", p_expr(_stats.ttest_1samp(dd, 0.0).pvalue))
    q = pooled_paired(data, "vlmnav_rule", "vlmnav-rule_full", track=None, seeds={1, 2, 3})
    if q is not None:
        w.macro("ruleLiftPooled", signed(q["diff"]))
        w.macro("ruleLiftPooledCI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")
    w.macro("ruleSigCells", words(int(sum(p_adj < 0.05 for p_adj in holm(ps)))))
    return pooled


def near_share(e):
    """The share of an episode's time the robot spends within 0.5 m of a person (footprint to body)."""
    return e["near_time"] / max(e["time"], 0.1)


def pooled_share(data, a_label, b_label, seeds=None, setups=("sidewalk", "crossing")):
    """Paired difference b - a in the share of time within 0.5 m of a person over both tracks (scene-cluster bootstrap)."""
    d, scenes = [], []
    for setup in setups:
        for t in ("goal", "language"):
            ia = {(e["seed"], e["env"]): e for e in data.eps(a_label, setup, t, seeds)}
            ib = {(e["seed"], e["env"]): e for e in data.eps(b_label, setup, t, seeds)}
            for k in sorted(set(ia) & set(ib)):
                d.append(near_share(ib[k]) - near_share(ia[k]))
                scenes.append((setup,) + k)
    if not d:
        return None
    lo, hi = cluster_bootstrap(d, scenes)
    return {"diff": float(np.mean(d)), "lo": lo, "hi": hi, "n": len(d)}


def dwa_part(w):
    """Section 5.4: a dynamic-window planner with the fixed rule's interface inputs (cvpr_jobs dwa), deciding every 0.5 s
    and every 0.1 s, against the models and the rule with the full interface on the same test episodes: success,
    pedestrian contact, falls, and the share of time within 0.5 m of a person."""
    data = Data(["bench_test"])
    seeds, cells = {1, 2, 3}, [(s_, t) for s_ in ("sidewalk", "crossing") for t in ("goal", "language")]
    others = ((f"qwen3.5-27b-vlmnav_{FULL}", "Qwen", "Qwen3.5-27B, interface"),
              (f"gemma-4-31b-vlmnav_{FULL}", "Gemma", "Gemma~4, interface"),
              ("vlmnav-rule_full", "Rule", "Fixed rule, interface"))

    def row(name, label, eps):
        cellv = [pct(rate(data.eps(label, s_, t, seeds))[0]) for s_, t in cells]
        return (f"{name} & " + " & ".join(cellv) + f" & {pct(rate(eps)[0])} & {pct(rate(eps, 'pedestrian_collision')[0])}"
                f" & {pct(rate(eps, 'fall')[0], 1)} & {pct(np.mean([near_share(e) for e in eps]), 1)} \\\\")

    rows = []
    n_eps = {lab: len(sum((data.eps(lab, s_, t, seeds) for s_, t in cells), [])) for lab in
             ("dwa-route_full", "dwa-route-fast_full")}
    route = all(n >= 300 for n in n_eps.values())  # (the planner keeps its start heading on the language track)
    variants = ((("dwa-route_full", "dwa", "Dynamic window, 0.5\\,s"),
                 ("dwa-route-fast_full", "dwaFast", "Dynamic window, 0.1\\,s"),
                 ("dwa_full", "dwaHead", "\\quad current heading, 0.5\\,s"),
                 ("dwa-fast_full", "dwaHeadFast", "\\quad current heading, 0.1\\,s")) if route else
                (("dwa_full", "dwa", "Dynamic window, 0.5\\,s"), ("dwa-fast_full", "dwaFast", "Dynamic window, 0.1\\,s")))
    if route:  # (the goal track does not use the heading option: the runs must agree episode by episode)
        for new, old in (("dwa-route_full", "dwa_full"), ("dwa-route-fast_full", "dwa-fast_full")):
            same = [paired(data.eps(old, s_, "goal", seeds), data.eps(new, s_, "goal", seeds))["diff"] for s_ in
                    ("sidewalk", "crossing")]
            outs = [(e["seed"], e["env"], e["outcome"]) for s_ in ("sidewalk", "crossing") for e in data.eps(new, s_, "goal", seeds)]
            olds = [(e["seed"], e["env"], e["outcome"]) for s_ in ("sidewalk", "crossing") for e in data.eps(old, s_, "goal", seeds)]
            print(f"[dwa] goal track {new} vs {old}: identical outcomes {sorted(outs) == sorted(olds)}, success diff {same}")
    for label, key, name in variants:
        eps = sum((data.eps(label, s_, t, seeds) for s_, t in cells), [])
        if len(eps) < 300:
            continue
        r, q = rate(eps), rate(eps, "pedestrian_collision")
        lang = sum((data.eps(label, s_, "language", seeds) for s_ in ("sidewalk", "crossing")), [])
        lang_falls = [e for e in lang if e["outcome"] == "fall"]
        w.macro(f"{key}FallLang", f"{pct(rate(lang, 'fall')[0], 1)}\\%")
        w.macro(f"{key}FallLangAway", f"{sum(e['final_dist'] > e['start_dist'] for e in lang_falls)} of {len(lang_falls)}")
        w.macro(f"{key}FallLangN", f"{len(lang_falls)} of {sum(e['outcome'] == 'fall' for e in eps)}")
        w.macro(f"{key}Succ", f"{pct(r[0])}\\%")
        w.macro(f"{key}SuccCI", f"[{pct(r[1])}, {pct(r[2])}]")
        w.macro(f"{key}Ped", f"{pct(q[0])}\\%")
        w.macro(f"{key}Fall", f"{pct(rate(eps, 'fall')[0], 1)}\\%")
        straight, falls = 0, 0  # (the planner's last command before each fall: walking straight at full speed?)
        for s_, t in cells:
            for seed in seeds:
                run = os.path.join(LOGS, "bench_test", label, f"{s_}-{t}-s{seed}")
                if not os.path.exists(os.path.join(run, "decisions.jsonl")):
                    continue
                last = {}
                for line in open(os.path.join(run, "decisions.jsonl")):
                    d = json.loads(line)
                    if d["t"] >= last.get(d["env"], (-1.0, None))[0]:
                        last[d["env"]] = (d["t"], d["cmd"])
                for line in open(os.path.join(run, "episodes.jsonl")):
                    e = json.loads(line)
                    if e["outcome"] == "fall" and e["env"] in last:
                        falls += 1
                        cmd = last[e["env"]][1]
                        straight += cmd[0] >= 0.8 - 1e-6 and abs(cmd[1]) < 1e-6 and abs(cmd[2]) < 1e-6
        w.macro(f"{key}FallStraight", f"{straight} of {falls}")
        w.macro(f"{key}Share", f"{pct(np.mean([near_share(e) for e in eps]), 1)}\\%")
        for other, otag, _ in others:
            for o, ot in (("goal_reached", ""), ("pedestrian_collision", "Ped")):
                d = pooled_paired(data, label, other, o, track=None, seeds=seeds)  # (the other minus the planner)
                if d is not None:
                    w.macro(f"{key}Vs{otag}{ot}", signed(d["diff"]))
                    w.macro(f"{key}Vs{otag}{ot}CI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
                    w.macro(f"{key}Vs{otag}{ot}P", p_expr(d["p"]))
            d = pooled_paired(data, label, other, track="goal", seeds=seeds)  # (goal track: no straight-ahead prior)
            if d is not None:
                w.macro(f"{key}Vs{otag}Goal", signed(d["diff"]))
                w.macro(f"{key}Vs{otag}GoalCI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
                w.macro(f"{key}Vs{otag}GoalP", p_expr(d["p"]))
            s = pooled_share(data, label, other, seeds)
            if s is not None:
                w.macro(f"{key}ShareVs{otag}", signed(s["diff"], 1))
                w.macro(f"{key}ShareVs{otag}CI", f"[{signed(s['lo'], 1)}, {signed(s['hi'], 1)}]")
        rows.append(row(name, label, eps))
    # the models' success against the planner at both decision rates, Holm-adjusted over the four comparisons
    tests = {}
    for label, key, _ in variants[:2]:
        for other, otag, _ in others[:2]:
            d = pooled_paired(data, label, other, track=None, seeds=seeds)
            if d is not None:
                tests[f"{key}Vs{otag}"] = d["p"]
    if len(tests) == 4:
        for k, p_ in zip(tests, holm(list(tests.values()))):
            w.macro(f"{k}PHolm", p_expr(p_, "Holm"))
        print("[dwa] success against the models, Holm over four:", {k: round(p_, 4) for k, p_ in
                                                                    zip(tests, holm(list(tests.values())))})
    falls = []
    for label, _, name in others:
        eps = sum((data.eps(label, s_, t, seeds) for s_, t in cells), [])
        if eps and rows:
            rows.append(row(name, label, eps))
            falls.append(rate(eps, "fall")[0])
    if rows:
        w.table("dwa.tex", rows)
        w.macro("dwaOthersFallMax", f"{pct(max(falls), 1)}\\%")


def dwa_seeds_part(w):
    """Supplement: the start-heading planner on seeds 4-6 (cvpr_jobs dwaseeds) against the models' and the rule's runs on
    the same episodes (logs/bench_seeds), a replication fixed before it ran: success and pedestrian contact pooled over
    the four cells (scene-cluster bootstrap, scene-level permutation test), Holm over the four success comparisons with
    the models."""
    data = Data(["bench_seeds"])
    seeds, cells = {4, 5, 6}, [(s_, t) for s_ in ("sidewalk", "crossing") for t in ("goal", "language")]
    planners = (("dwa-route_full", "dwaRep"), ("dwa-route-fast_full", "dwaRepFast"))
    others = ((f"qwen3.5-27b-vlmnav_{FULL}", "Qwen"), (f"gemma-4-31b-vlmnav_{FULL}", "Gemma"), ("vlmnav-rule_full", "Rule"))
    if any(len(sum((data.eps(lab, s_, t, seeds) for s_, t in cells), [])) < 300 for lab, _ in planners):
        return
    tests = {}
    for label, key in planners:
        eps = sum((data.eps(label, s_, t, seeds) for s_, t in cells), [])
        r = rate(eps)
        w.macro(f"{key}Succ", f"{pct(r[0])}\\%")
        w.macro(f"{key}SuccCI", f"[{pct(r[1])}, {pct(r[2])}]")
        w.macro(f"{key}Fall", f"{pct(rate(eps, 'fall')[0], 1)}\\%")
        for other, otag in others:
            for o, ot in (("goal_reached", ""), ("pedestrian_collision", "Ped")):
                d = pooled_paired(data, label, other, o, track=None, seeds=seeds)  # (the other minus the planner)
                if d is None:
                    continue
                w.macro(f"{key}Vs{otag}{ot}", signed(d["diff"]))
                w.macro(f"{key}Vs{otag}{ot}CI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
                w.macro(f"{key}Vs{otag}{ot}P", p_expr(d["p"]))
                if o == "goal_reached" and otag != "Rule":
                    tests[f"{key}Vs{otag}"] = d["p"]
            d = pooled_paired(data, label, other, track="goal", seeds=seeds)  # (goal track alone: exact McNemar)
            if d is not None:
                w.macro(f"{key}Vs{otag}Goal", signed(d["diff"]))
                w.macro(f"{key}Vs{otag}GoalCI", f"[{signed(d['lo'])}, {signed(d['hi'])}]")
                w.macro(f"{key}Vs{otag}GoalP", p_expr(d["p"]))
            sh = pooled_share(data, label, other, seeds)
            if sh is not None:
                w.macro(f"{key}ShareVs{otag}", signed(sh["diff"], 1))
                w.macro(f"{key}ShareVs{otag}CI", f"[{signed(sh['lo'], 1)}, {signed(sh['hi'], 1)}]")
    if len(tests) == 4:
        adj = holm(list(tests.values()))
        for k, p_ in zip(tests, adj):
            w.macro(f"{k}PHolm", p_expr(p_, "Holm"))
        print("[dwa seeds 4-6] success against the models, Holm over four:", {k: round(p_, 4) for k, p_ in zip(tests, adj)})
    # the largest advantage of a model over the planner that any 95% interval allows (both seed sets, both rates)
    his = []
    for data_, seeds_ in ((Data(["bench_test"]), {1, 2, 3}), (data, seeds)):
        for label, _ in planners:
            for other, otag in others[:2]:
                d = pooled_paired(data_, label, other, track=None, seeds=seeds_)
                if d is not None:
                    his.append(d["hi"])
    if len(his) == 8:
        w.macro("dwaMaxModelAdv", signed(max(his)))
        print(f"[dwa] largest model advantage over the planner within any 95% interval: {100 * max(his):+.1f} points")
    for other, otag in others:
        eps = sum((data.eps(other, s_, t, seeds) for s_, t in cells), [])
        r_ = rate(eps)
        w.macro(f"dwaRepModel{otag}Succ", f"{pct(r_[0])}\\%")
        w.macro(f"dwaRepModel{otag}SuccCI", f"[{pct(r_[1])}, {pct(r_[2])}]")
    w.macro("dwaRepN", str(len(sum((data.eps(planners[0][0], s_, t, seeds) for s_, t in cells), []))))


def anticip_part(w):
    """Sections 5.2 and 5.5: what anticipation needs (cvpr_jobs anticip). The full interface with the tracked people's
    velocities set to zero (where people are, not where they are going) and with ideal tracks limited to the camera's
    90 degree view, against the full interface on the same episodes (goal track, both setups pooled; the models against
    the factorial's full configuration, the deterministic rule exactly against its own); and the camera tracker against
    the ideal tracks in its view (what detection alone costs)."""
    data = Data(["bench_fact", "bench_anticip", "bench_e3", "bench_test"])
    seeds, rows = {1, 2, 3}, []
    for who, short, ref, name in (("qwen3.5-27b-vlmnav", "Qwen", "qwen3.5-27b-vlmnav_f111111", "Qwen3.5-27B"),
                                  ("gemma-4-31b-vlmnav", "Gemma", "gemma-4-31b-vlmnav_f111111", "Gemma~4 31B"),
                                  ("vlmnav-rule", "Rule", "vlmnav-rule_full", "Fixed rule")):
        cells = []
        for cond, tag in (("full-static", "Static"), ("full-fov", "Fov")):
            for o, ot in (("goal_reached", "Succ"), ("pedestrian_collision", "Ped")):
                q = pooled_paired(data, ref, f"{who}_{cond}", o, seeds=seeds)
                if q is None or q["n"] < 150:
                    cells.append("--")
                    continue
                w.macro(f"anticip{tag}{short}{ot}", signed(q["diff"]))
                w.macro(f"anticip{tag}{short}{ot}CI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")
                w.macro(f"anticip{tag}{short}{ot}P", fmt_p(q["p"]))
                cells.append(f"{signed(q['diff'])} \\scriptsize[{signed(q['lo'])}, {signed(q['hi'])}]\\normalsize")
        ref_eps = sum((data.eps(ref, s_, "goal", seeds) for s_ in ("sidewalk", "crossing")), [])
        if ref_eps and any(c != "--" for c in cells):
            rows.append(f"{name} & {pct(rate(ref_eps)[0])} & {pct(rate(ref_eps, 'pedestrian_collision')[0])} & "
                        + " & ".join(cells) + " \\\\")
        q = pooled_paired(data, f"{who}_full-fov", f"{who}_full-camera", seeds=seeds)  # (what detection alone costs)
        if q is not None and q["n"] >= 150:
            w.macro(f"anticipCamVsFov{short}", signed(q["diff"]))
            w.macro(f"anticipCamVsFov{short}CI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")
    if rows:
        w.table("anticip.tex", rows)


def latency_loop_part(w):
    """Section 5.6: inference latency in the loop (cvpr_jobs latency): each decision takes effect 0.2 s or 0.3 s after its
    observation, against no latency on the same episodes (goal track, both setups pooled; the models against the
    factorial's full configuration, the rule exactly against its own)."""
    data = Data(["bench_fact", "bench_latency", "bench_test"])
    for who, short, ref in (("qwen3.5-27b-vlmnav", "Qwen", "qwen3.5-27b-vlmnav_f111111"),
                            ("gemma-4-31b-vlmnav", "Gemma", "gemma-4-31b-vlmnav_f111111"),
                            ("vlmnav-rule", "Rule", "vlmnav-rule_full")):
        for cond, tag in (("full-lat02", "Two"), ("full-lat03", "Three")):
            for o, ot in SHORT.items():
                q = pooled_paired(data, ref, f"{who}_{cond}", o, seeds={1, 2, 3})
                if q is None or q["n"] < 150:
                    continue
                w.macro(f"latencyLoop{tag}{short}{ot}", signed(q["diff"]))
                w.macro(f"latencyLoop{tag}{short}{ot}CI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")


def perception_part(w):
    """Section 5.5: the interface with the head camera's detector and tracker (90 deg) and with a noisy 360 deg tracker,
    against ideal 360 deg tracks (the factorial's full configuration, same servers), goal track; and the camera tracker's
    accuracy against the simulator's people in view (within 8 m and 40 deg, matched within 1 m)."""
    import glob as _glob
    import math as _math

    data = Data(["bench_fact", "bench_e3"])
    found = False
    for m, short in (("qwen3.5-27b-vlmnav", "Qwen"), ("gemma-4-31b-vlmnav", "Gemma")):
        for cond, tag in (("full-camera", "Camera"), ("full-noisy", "Noisy")):
            a_all, b_all = [], []
            for setup in ("sidewalk", "crossing"):
                a, b = data.eps(f"{m}_f111111", setup, "goal"), data.eps(f"{m}_{cond}", setup, "goal")
                if not b:
                    continue
                found = True
                p = paired(a, b)
                w.macro(f"perc{tag}{short}{setup.capitalize()}", signed(p["diff"]))
                w.macro(f"perc{tag}{short}{setup.capitalize()}Succ", f"{pct(rate(b)[0])}\\%")
                a_all += [(setup, e) for e in a]
                b_all += [(setup, e) for e in b]
            if b_all:
                ia = {(s_, e["seed"], e["env"]): e for s_, e in a_all}
                ib = {(s_, e["seed"], e["env"]): e for s_, e in b_all}
                keys = sorted(set(ia) & set(ib))
                for o, ot in (("goal_reached", "Succ"), ("pedestrian_collision", "Ped")):
                    d = np.array([float(ib[k]["outcome"] == o) - float(ia[k]["outcome"] == o) for k in keys])
                    lo, hi = bootstrap(d)
                    w.macro(f"perc{tag}{short}{ot}Pooled", signed(d.mean()))
                    w.macro(f"perc{tag}{short}{ot}PooledCI", f"[{signed(lo)}, {signed(hi)}]")
                    w.macro(f"perc{tag}{short}{ot}PooledP", p_expr(mcnemar(np.array([ia[k]["outcome"] == o for k in keys]),
                                                                           np.array([ib[k]["outcome"] == o for k in keys]))))
            # the share of the interface's gain over plain VLMnav (same servers) that this tracker keeps
            ideal = pooled_paired(data, f"{m}_f000000", f"{m}_f111111")
            this = pooled_paired(data, f"{m}_f000000", f"{m}_{cond}")
            if ideal and this and ideal["diff"] > 0:
                w.macro(f"percKeep{tag}{short}", f"{pct(this['diff'] / ideal['diff'])}\\%")
                w.macro(f"percLift{tag}{short}", signed(this["diff"]))
                w.macro(f"percLift{tag}{short}CI", f"[{signed(this['lo'])}, {signed(this['hi'])}]")
                w.macro(f"percLiftIdeal{short}", signed(ideal["diff"]))
                w.macro(f"percLiftIdeal{short}CI", f"[{signed(ideal['lo'])}, {signed(ideal['hi'])}]")
    if not found:
        return
    # per model and cell (supplement): ideal tracks, then each tracker with its paired difference and exact McNemar test
    cells, ps = {}, []  # (Holm over the eight comparisons: two models, two setups, two trackers)
    for m in MODELS:
        for setup in ("sidewalk", "crossing"):
            a = data.eps(f"{m}_f111111", setup, "goal")
            for cond in ("full-camera", "full-noisy"):
                b = data.eps(f"{m}_{cond}", setup, "goal")
                if b:
                    cells[(m, setup, cond)] = (rate(b), paired(a, b))
                    ps.append(cells[(m, setup, cond)][1]["p"])
    adj = dict(zip(list(cells), holm(ps))) if ps else {}
    trows = []
    for m, name in MODELS.items():
        for setup in ("sidewalk", "crossing"):
            r_a = rate(data.eps(f"{m}_f111111", setup, "goal"))
            r_0 = rate(data.eps(f"{m}_f000000", setup, "goal"))  # (VLMnav's arrows on the same servers)
            row = [f"{pct(r_0[0])}", f"{pct(r_a[0])} \\scriptsize[{pct(r_a[1])}, {pct(r_a[2])}]\\normalsize"]
            for cond in ("full-camera", "full-noisy"):
                if (m, setup, cond) not in cells:
                    row.append("--")
                    continue
                r_b, p = cells[(m, setup, cond)]
                row.append(f"{pct(r_b[0])} ({signed(p['diff'])} \\scriptsize[{signed(p['lo'])}, {signed(p['hi'])}], "
                           f"{p_expr(adj[(m, setup, cond)])}\\normalsize)")
            trows.append(f"{name} & {setup.capitalize()} & " + " & ".join(row) + " \\\\")
    w.table("perception.tex", trows)
    rdata = Data(["bench", "bench_test", "bench_e3"])  # (the rule does not sample: an exact comparison)
    seeds = {1, 2, 3}
    for o, ot in (("goal_reached", "Succ"), ("pedestrian_collision", "Ped")):
        r = pooled_paired(rdata, "vlmnav-rule_full", "vlmnav-rule_full-camera", o, seeds=seeds)
        if r:
            w.macro(f"percCameraRule{ot}", signed(r["diff"]))
            w.macro(f"percCameraRule{ot}CI", f"[{signed(r['lo'])}, {signed(r['hi'])}]")
    ideal = pooled_paired(rdata, "vlmnav_rule", "vlmnav-rule_full", seeds=seeds)
    this = pooled_paired(rdata, "vlmnav_rule", "vlmnav-rule_full-camera", seeds=seeds)
    if ideal and this and ideal["diff"] > 0:
        w.macro("percKeepCameraRule", f"{pct(this['diff'] / ideal['diff'])}\\%")
    tp = fn = fp = 0
    pos, vel = [], []
    for f in _glob.glob(os.path.join(LOGS, "bench_e3", "*full-camera*", "*", "perception.jsonl")):
        for line in open(f):
            r = json.loads(line)
            truth = [q for q in r["truth"] if q[0] > 0.3 and abs(_math.degrees(_math.atan2(q[1], q[0]))) < 40
                     and _math.hypot(q[0], q[1]) < 8]
            tracked, used = list(r["tracked"]), set()
            for q in truth:
                best = min(((_math.hypot(q[0] - t[0], q[1] - t[1]), k) for k, t in enumerate(tracked) if k not in used),
                           default=(9.0, -1))
                if best[0] < 1.0:
                    tp += 1
                    used.add(best[1])
                    t = tracked[best[1]]
                    pos.append(best[0])
                    vel.append(_math.hypot(q[2] - t[2], q[3] - t[3]))
                else:
                    fn += 1
            fp += sum(1 for k, t in enumerate(tracked) if k not in used and _math.hypot(t[0], t[1]) < 8
                      and t[0] > 0.3 and abs(_math.degrees(_math.atan2(t[1], t[0]))) < 40)
    if tp:
        w.macro("trackRecall", f"{pct(tp / (tp + fn))}\\%")
        w.macro("trackPrecision", f"{pct(tp / (tp + fp))}\\%")
        w.macro("trackPosErr", f"{np.median(pos):.2f}")
        w.macro("trackVelErr", f"{np.median(vel):.2f}")


def robustness_part(w):
    """Supplement and Section 5: an attentive crowd (every pedestrian notices the robot), the people text on the test
    seeds, and the test-retest replicate of the factorial's corners."""
    data = Data(["bench", "bench_test", "bench_fact", "bench_aware2"])
    seeds, retest_full = {1, 2, 3}, []
    for m, short in (("qwen3.5-27b-vlmnav", "Qwen"), ("gemma-4-31b-vlmnav", "Gemma")):
        # people text against the same-server plain configuration (goal track)
        lifts = []
        for setup in ("sidewalk", "crossing"):
            a, b = data.eps(f"{m}_f000000", setup, "goal", seeds), data.eps(f"{m}_peopletext", setup, "goal", seeds)
            if a and b:
                lifts.append(paired(a, b)["diff"])
        if lifts:
            w.macro(f"peopleText{short}", " and ".join(signed(x) for x in lifts))
        q = pooled_paired(data, f"{m}_f000000", f"{m}_peopletext", seeds=seeds)  # (both setups; pedestrians too)
        if q is not None:
            w.macro(f"peopleText{short}Pooled", signed(q["diff"]))
            w.macro(f"peopleText{short}PooledCI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")
            w.macro(f"peopleText{short}PooledP", p_digits(q["p"]))
            q = pooled_paired(data, f"{m}_f000000", f"{m}_peopletext", "pedestrian_collision", seeds=seeds)
            w.macro(f"peopleText{short}Ped", signed(q["diff"]))
            w.macro(f"peopleText{short}PedCI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")
        # attentive crowd: the interface's lift with and without
        out = []
        for setup in ("sidewalk", "crossing"):
            a, b = data.eps(f"{m}_base", setup, "goal", seeds), data.eps(f"{m}_full", setup, "goal", seeds)
            if a and b:
                out.append(paired(a, b)["diff"])
        if out:
            w.macro(f"awareLift{short}", " and ".join(signed(x) for x in out))
        ref = []  # (the same lift with the default crowd: the factorial's corners, run on the same servers)
        for setup in ("sidewalk", "crossing"):
            a, b = data.eps(f"{m}_f000000", setup, "goal", seeds), data.eps(f"{m}_f111111", setup, "goal", seeds)
            if a and b:
                ref.append(paired(a, b)["diff"])
        if ref:
            w.macro(f"awareRef{short}", " and ".join(signed(x) for x in ref))
        aw = Data(["bench_aware2"])  # (alone: its labels repeat those of the default crowd's runs)
        q = pooled_paired(aw, f"{m}_base", f"{m}_full", seeds=seeds)
        if q is not None and q["n"] >= 150:
            w.macro(f"awareLift{short}Pooled", signed(q["diff"]))
            w.macro(f"awareLift{short}PooledCI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")
            dd = []  # (the lift's change with the attentive crowd, episode by episode)
            for setup in ("sidewalk", "crossing"):
                ka = {(e["seed"], e["env"]): e for e in aw.eps(f"{m}_base", setup, "goal", seeds)}
                kb = {(e["seed"], e["env"]): e for e in aw.eps(f"{m}_full", setup, "goal", seeds)}
                ra = {(e["seed"], e["env"]): e for e in data.eps(f"{m}_f000000", setup, "goal", seeds)}
                rb = {(e["seed"], e["env"]): e for e in data.eps(f"{m}_f111111", setup, "goal", seeds)}
                for k in sorted(set(ka) & set(kb) & set(ra) & set(rb)):
                    win = lambda e: float(e["outcome"] == "goal_reached")  # noqa: E731
                    dd.append((win(kb[k]) - win(ka[k])) - (win(rb[k]) - win(ra[k])))
            if dd:
                lo, hi = bootstrap(np.array(dd))
                w.macro(f"awareLiftChange{short}", signed(np.mean(dd)))
                w.macro(f"awareLiftChange{short}CI", f"[{signed(lo)}, {signed(hi)}]")
        for o, ot in (("goal_reached", "Succ"), ("pedestrian_collision", "Ped")):
            q = pooled_paired(aw, "vlmnav-rule_full", f"{m}_full", o, seeds=seeds)
            if q is not None and q["n"] >= 150:
                w.macro(f"awareRuleVs{short}{ot}", signed(q["diff"]))
                w.macro(f"awareRuleVs{short}{ot}CI", f"[{signed(q['lo'])}, {signed(q['hi'])}]")
        # test-retest: the factorial's corners against the earlier runs of the same configurations
        diffs = []
        for setup in ("sidewalk", "crossing"):
            for x, y in ((m, f"{m}_f000000"), (f"{m}_{FULL}", f"{m}_f111111")):
                a, b = data.eps(x, setup, "goal", seeds), data.eps(y, setup, "goal", seeds)
                if a and b:
                    diffs.append(paired(a, b)["diff"])
                    retest_full.extend([abs(diffs[-1])] if y.endswith("f111111") else [])
        replicate = Data(["bench_contacts"])  # (and the contact-logged replicate of the main runs, both tracks)
        for setup in ("sidewalk", "crossing"):
            for track in ("goal", "language"):
                a, b = data.eps(m, setup, track, seeds), replicate.eps(m, setup, track, seeds)
                if a and b:
                    diffs.append(paired(a, b)["diff"])
        if diffs:
            w.macro(f"retestMax{short}", pct(max(abs(d) for d in diffs)))
        if short == "Qwen":  # (two runs on two GPUs, the replicate and the plain corner, against the one-GPU run)
            same, cross = [], []
            for setup in ("sidewalk", "crossing"):
                main, rep, corner = (data.eps(m, setup, "goal", seeds), replicate.eps(m, setup, "goal", seeds),
                                     data.eps(f"{m}_f000000", setup, "goal", seeds))
                if rep and corner:
                    same.append(paired(rep, corner))
                for other in (corner, rep):  # (each two-GPU run against the one-GPU run)
                    if main and other:
                        cross.append(paired(main, other))
            if same and cross:
                w.macro("retestSameServerQwen", pct(max(abs(q["diff"]) for q in same)))
                w.macro("retestCrossServerQwen", pct(max(abs(q["diff"]) for q in cross)))
            corner = [e for s in ("sidewalk", "crossing") for e in data.eps(f"{m}_f111111", s, "goal", seeds)]
            if len(corner) == 192:  # (the factorial's full corner on the goal track, for the provenance note)
                w.macro("retestFullCornerQwenGoal", f"{pct(rate(corner)[0])}\\%")
    if retest_full:
        w.macro("retestMaxFull", pct(max(retest_full)))


def agreement_part(w):
    """Section 5.4: how often a model with the interface chooses what the fixed rule would (the clear arrow nearest the
    goal's bearing, recomputed from each logged decision), and how it deviates (test runs, goal track)."""
    import glob as _glob
    import math as _math

    ang = [-40, -30, -20, -10, 0, 10, 20, 30, 40]
    for m, short in (("qwen3.5-27b-vlmnav", "Qwen"), ("gemma-4-31b-vlmnav", "Gemma")):
        n = agree = moves = other = adjacent = 0
        for f in _glob.glob(os.path.join(LOGS, "bench_test", f"{m}_{FULL}", "*-goal-s*", "decisions.jsonl")):
            for line in open(f):
                r = json.loads(line)
                free, goal, a = r.get("free"), r.get("goal_b"), r["action"]
                if not free or goal is None:
                    continue
                target = _math.degrees(_math.atan2(goal[1], goal[0]))
                clear = [k for k in range(9) if free[k] >= 0.8]
                rule = min(clear, key=lambda k: (abs(ang[k] - target), -free[k])) if clear else None
                n += 1
                if a[0] in "LRB":
                    moves += 1
                elif a.startswith("0"):
                    agree += rule is None
                else:
                    choice = ang.index(int(a.split("(")[1].split(" ")[0]))
                    if choice == rule:
                        agree += 1
                    else:
                        other += 1
                        adjacent += rule is not None and abs(ang[choice] - ang[rule]) == 10
        if n:
            w.macro(f"agree{short}", f"{pct(agree / n)}\\%")
            w.macro(f"agreeMoves{short}", f"{pct(moves / n)}\\%")
            w.macro(f"agreeAdjacent{short}", f"{pct(adjacent / max(other, 1))}\\%")


DEV_CONDITIONS = [  # (label suffix, description), in the order they were tried
    ("base", "VLMnav (1.0\\,s)"), ("avoid", "+ avoidance prompt"), ("people", "+ people text"),
    ("avoid-people", "+ avoidance prompt, people text"), ("motion", "+ anticipation arrows"),
    ("avoid-motion", "+ avoidance prompt, anticipation arrows"),
    ("avoid-people-motion", "+ avoidance prompt, people text, anticipation arrows"),
    ("avoid-fast-evasive", "+ avoidance prompt, 0.5\\,s, moves"),
    ("avoid-fast-evasive-motion", "+ avoidance prompt, 0.5\\,s, moves, anticipation arrows (stack)"),
    ("avoid-fast-evasive-people-motion", "stack + people text"), ("stack-safe", "stack, lidar-checked moves"),
    ("stack-safe-people", "stack, lidar-checked moves, people text"), ("stack-safe-q", "stack, lidar-checked moves, 0.25\\,s"),
    ("stack-safe-xprompt", "stack, lidar-checked moves, crosswalk rule in the prompt"),
    ("stack-safe-road", "stack, lidar-checked moves, roadway map"),
    ("stack-safe-lidar", "stack, lidar-checked moves, lidar arrows"),
    ("stack-safe-lidar-360", "\\quad + 360$^\\circ$ tracker"), ("stack-safe-lidar-360-wide", "\\quad + 0.40\\,m corridor"),
    ("stack-safe-road-lidar-360-wide", "\\quad + roadway map (full interface)"),
    ("stack-safe-road-lidar-360-wide-turn", "\\quad + turns in place"),
    ("base-fast", "VLMnav at 0.5\\,s"), ("base-q", "VLMnav at 0.25\\,s"),
]


def dev_part(w):
    """Supplement: every development condition (seeds 7-8, goal track, 64 episodes per cell) with success and
    pedestrian contact per model, and the paired success difference to VLMnav (exploratory, no multiplicity
    correction)."""
    data = Data(["bench_dev"])
    seeds = {7, 8}
    rows = []
    crossing_desc = {"stack-safe-road-lidar-360-wide": "stack, lidar-checked moves, roadway map, lidar arrows, 360$^\\circ$ "
                                                       "tracker, 0.40\\,m corridor (full interface)",
                     "stack-safe-road-lidar-360-wide-turn": "\\quad + turns in place"}
    for setup in ("sidewalk", "crossing"):
        for cond, desc in DEV_CONDITIONS:
            if setup == "crossing":
                desc = crossing_desc.get(cond, desc)
            cells, any_ = [], False
            for m in MODELS:
                eps = data.eps(f"{m}_{cond}", setup, "goal", seeds)
                if not eps:
                    cells.append("-- & --")
                    continue
                any_ = True
                base = data.eps(f"{m}_base", setup, "goal", seeds)
                sr, ped = rate(eps)[0], rate(eps, "pedestrian_collision")[0]
                d = "" if cond == "base" else f" ({signed(paired(base, eps)['diff'])})"
                cells.append(f"{pct(sr)}{d} & {pct(ped)}")
            if any_:
                rows.append(f"{setup.capitalize()} & {desc} & " + " & ".join(cells) + " \\\\")
    w.table("dev.tex", rows)


def rate_part(w):
    """Section 5.6: decision rate on the development set (seeds 7-8; plain VLMnav at 1.0/0.5/0.25 s, the stack with
    lidar-checked moves at 0.5/0.25 s), the stop share, and single-decision latency on idle servers."""
    data = Data(["bench_dev"])
    seeds = {7, 8}
    for m, short in (("qwen3.5-27b-vlmnav", "Qwen"), ("gemma-4-31b-vlmnav", "Gemma")):
        base = data.eps(f"{m}_base", "sidewalk", "goal", seeds)
        if not base:
            continue
        for cond, tag in (("base-fast", "Half"), ("base-q", "Quarter")):
            p = paired(base, data.eps(f"{m}_{cond}", "sidewalk", "goal", seeds))
            w.macro(f"devRate{tag}{short}", signed(p["diff"]))
            w.macro(f"devRate{tag}{short}CI", f"[{signed(p['lo'])}, {signed(p['hi'])}]")
        p = paired(data.eps(f"{m}_stack-safe", "sidewalk", "goal", seeds), data.eps(f"{m}_stack-safe-q", "sidewalk",
                                                                                      "goal", seeds))
        w.macro(f"devStackQuarter{short}", signed(p["diff"]))
        w.macro(f"devStackQuarter{short}CI", f"[{signed(p['lo'])}, {signed(p['hi'])}]")
        stops = {}
        for cond in ("base", "base-fast", "base-q"):
            n = k = 0
            for seed in seeds:
                f = os.path.join(LOGS, "bench_dev", f"{m}_{cond}", f"sidewalk-goal-s{seed}", "decisions.jsonl")
                for line in open(f):
                    a = json.loads(line).get("action") or ""
                    n += 1
                    k += a.startswith("0")
            stops[cond] = k / max(n, 1)
        w.macro(f"devStop{short}", f"{pct(stops['base'])}\\%")
        w.macro(f"devStopHalf{short}", f"{pct(stops['base-fast'])}\\%")
        w.macro(f"devStopQuarter{short}", f"{pct(stops['base-q'])}\\%")
    for name, short in (("latency_qwen27.json", "Qwen"), ("latency_gemma4.json", "Gemma")):
        path = os.path.join(LOGS, "bench_latency", name)
        if os.path.exists(path):
            lat = json.load(open(path))
            w.macro(f"latency{short}", f"{lat['median_s']:.2f}")


PLANS = {  # (plan file: the analysis it fixed, planned or exploratory)
    "promotion_rule.md": ("The \\PAI's test configuration (selection rule)", "planned"),
    "plan_cvpr.md": ("Factorial; lift across models; onboard trackers; attentive crowd; rule equivalence", "planned"),
    "plan_dwaseeds.md": ("Planner replication, seeds 4--6", "planned"),
    "plan_students.md": ("Lidar and depth policies", "planned"),
    "plan_realism_cl.md": ("Realism: Qwen3.5-27B and Gemma~4 with the \\PAI", "planned"),
    "plan_realism_cl_named.md": ("Realism: named actions", "exploratory"),
    "plan_realism_cl_named_rep.md": ("Realism: named actions, replication on seeds 4--6", "planned"),
    "plan_realism_cl_nav.md": ("Realism: CityWalker and EgoActor-8B", "planned"),
    "plan_realism_cl_nav_more.md": ("Realism: LightNav-0 and InternVLA-N1 (System~2)", "exploratory"),
    "plan_sanity_nopeople.md": ("Episodes without pedestrians", "planned"),
    "plan_realism_cl_camera.md": ("Realism with the camera tracker: Qwen3.5-27B", "planned"),
    "plan_crowd_shift.md": ("Doubled crowd", "planned"),
    "plan_camera_citywalker.md": ("CityWalker with an eye-height camera", "planned"),
    "plan_orca.md": ("ORCA", "exploratory"),
    "plan_realism_cl_camera_gemma.md": ("Realism with the camera tracker: Gemma~4 (amendment)", "planned"),
    "plan_crowd_shift_orca.md": ("ORCA under the doubled crowd (amendment)", "exploratory"),
    "plan_students_camera_rep.md": ("Students against the camera-tracker models, replication on seeds 4--6", "planned"),
    "plan_planners_camera.md": ("Planner and ORCA with the camera tracker", "exploratory"),
    "plan_planners_camera_rep.md": ("Planner and ORCA with the camera tracker, replication on seeds 4--6", "planned"),
}


def plans_part(w):
    """Supplement table: every analysis plan with the time it was fixed (last modification, UTC) and the first 16 hex
    digits of the SHA-256 of its contents, as listed in plans/README.md and checked here against the files."""
    import hashlib

    folder = os.path.join(w.out, "plans")
    rows = []
    for line in open(os.path.join(folder, "README.md")):
        m = re.match(r"^- `([^`]+)`: ([0-9-]+) ([0-9:]+), `([0-9a-f]+)`", line)
        if not m:
            continue
        name, day, clock, digest = m.groups()
        real = hashlib.sha256(open(os.path.join(folder, name), "rb").read()).hexdigest()
        assert real.startswith(digest), f"{name}: README hash {digest} does not match the file ({real[:16]})"
        what, kind = PLANS[name]
        rows.append((f"{day} {clock}", f"{what} & {kind} & {day[5:]} {clock[:5]} & \\texttt{{{digest}}} \\\\"))
    assert len(rows) == len(PLANS), "a plan is missing from plans/README.md"
    w.table("plans.tex", [r for _, r in sorted(rows)])
    w.macro("numPlans", str(len(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.path.join(REPO, "paper", "sidestep_bench"))
    args = parser.parse_args()
    w = Writer(args.out)
    main_grid(w)
    eff = factorial_part(w)
    if eff:
        factorial_figure(w, eff, factorial_rows("goal"))
        lang_factorial_part(w, eff)
        rule_factorial_part(w, eff)
    sens_part(w)
    test_part(w)
    models_part(w)
    choices_part(w)
    realism_part(w)
    realism_cl_part(w)
    leaderboard_part(w)
    benchmark_tests_part(w)
    sanity_part(w)
    citywalker_check_part(w)
    crowd_part(w)
    camera_eye_part(w)
    cost_part(w)
    rate_part(w)
    teacher_part(w)
    teaser_part(w)
    qualitative_part(w)
    contact_shift_part(w)
    social_part(w)
    by_kind_part(w)
    think_part(w)
    perceive_part(w)
    dev_part(w)
    agreement_part(w)
    rule_part(w)
    dwa_part(w)
    dwa_seeds_part(w)
    students_part(w)
    students_rep_part(w)
    camref_part(w)
    camref_rep_part(w)
    perception_part(w)
    anticip_part(w)
    latency_loop_part(w)
    robustness_part(w)
    plans_part(w)
    w.close()
    print(f"{len(w.macros)} macros written to {args.out}/numbers/macros.tex")


if __name__ == "__main__":
    main()
