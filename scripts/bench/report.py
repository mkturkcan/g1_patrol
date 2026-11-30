"""Tables and figures of Sidestep results (``scripts/bench/run.py``, ``run_policy.py``).

Reads every ``<root>/<model>/<run>/{config,metrics}.json`` and ``episodes.jsonl``, pools the episodes of a model by
setup, track and frames (renders or Cosmos transfers) over seeds, and writes to ``--out``:

* ``results.json``: per cell, :func:`g1_patrol.bench.protocol.summarize` with 95% intervals (Wilson for rates,
  bootstrap over episodes for progress);
* ``main_table.tex`` / ``main_table.md``: success, pedestrian / structure / roadway contacts, progress, SPL and
  contacts per 10 m for each model, setup and track;
* ``paired.json``: per pair of models (or of frames) on the same episodes, the mean per-episode difference in progress
  and in contacts with bootstrap intervals;
* ``outcomes.pdf``: how the episodes end, per model, setup and track.

Usage:
    python scripts/bench/report.py --root logs/bench --out logs/bench/report
"""

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

from g1_patrol.bench.protocol import CONTACTS, DISPLAY_NAMES, bootstrap, summarize, wilson

ORDER = ["idle", "forward", "goal_seeker", "rl_teacher"]


MAX_FAILURES = 0.005  # as scripts/bench/run.py: runs with more failed requests or transfers are not results


def failures(run):
    """Share of a run's decisions whose model request failed, from its log (runs from before ``run.py`` checked it)."""
    n = bad = 0
    for line in open(os.path.join(run, "decisions.jsonl")):
        n += 1
        bad += json.loads(line).get("error") is not None
    return bad / max(n, 1)


def load(root):
    cells = defaultdict(list)  # (model, setup, track, frames) -> episodes (with the seed)
    for cfg_path in glob.glob(os.path.join(root, "*", "*", "config.json")):
        run = os.path.dirname(cfg_path)
        if not os.path.exists(os.path.join(run, "metrics.json")):
            continue
        m = json.load(open(os.path.join(run, "metrics.json")))
        bad = max(failures(run) if os.path.exists(os.path.join(run, "decisions.jsonl")) else 0.0,
                  (m.get("transfer_failures") or 0) / max(m.get("decisions") or 1, 1))
        if bad > MAX_FAILURES:
            print(f"[report] skipped {run}: {bad:.1%} of requests or transfers failed")
            continue
        cfg = json.load(open(cfg_path))
        frames = "cosmos" if cfg.get("cosmos") else "render"
        eps = [json.loads(line) for line in open(os.path.join(run, "episodes.jsonl")) if line.strip()]
        cells[(cfg["model"], cfg["setup"], cfg["track"], frames)].extend(eps)
    return cells


def progress_of(e):
    if e["outcome"] == "goal_reached":
        return 1.0
    return float(np.clip(1.0 - e["final_dist"] / max(e["start_dist"], 1e-6), 0.0, 1.0))


def ped_per10m(eps, reps: int = 2000, seed: int = 0):
    """Pedestrian contacts per 10 m walked (all episodes' contacts over their summed path length), with a 95% bootstrap
    interval over episodes."""
    hits = np.array([e["outcome"] == "pedestrian_collision" for e in eps], dtype=float)
    path = np.array([e["path_len"] for e in eps])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(eps), (reps, len(eps)))
    boot = 10 * hits[idx].sum(1) / np.maximum(path[idx].sum(1), 1e-6)
    return float(10 * hits.sum() / max(path.sum(), 1e-6)), [float(x) for x in np.percentile(boot, [2.5, 97.5])]


def cell_stats(eps):
    m = summarize(eps)
    n = len(eps)
    for o in ("goal_reached", "pedestrian_collision", "obstacle_collision", "roadway"):
        m[f"{o}_ci"] = wilson(sum(e["outcome"] == o for e in eps), n)
    m["progress_ci"] = bootstrap(np.array([progress_of(e) for e in eps]))
    m["ped_per10m"], m["ped_per10m_ci"] = ped_per10m(eps)
    return m


def fmt_pvalue(p: float) -> str:
    """A p-value for a table: "$<$0.001", else two decimals (three below 0.01 and where two would hide the side of
    0.05), as in the paper's generated numbers (cvpr_numbers.p_digits)."""
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}" if p < 0.01 or 0.045 <= p < 0.055 else f"{p:.2f}"


def tex_signed(x: float, digits: int = 0, scale: float = 100.0) -> str:
    """A signed number for LaTeX tables (``scale`` times ``x``): a minus sign, and a value that rounds to zero keeps its
    sign with up to two more decimals (an exact zero prints as 0)."""
    v = scale * x
    out = f"{v:+.{digits}f}"
    for extra in (1, 2):
        if float(out) != 0:
            break
        out = f"{v:+.{digits + extra}f}"
    if float(out) == 0:
        return f"{0:.{digits}f}"
    return out.replace("-", "$-$")


def mcnemar(x: np.ndarray, y: np.ndarray) -> float:
    """Exact two-sided McNemar test of paired binary outcomes ``x`` and ``y`` (the binomial test on the discordant
    pairs)."""
    b, c = int(np.sum(x & ~y)), int(np.sum(~x & y))
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as given)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def permutation_p(d: np.ndarray, reps: int = 20000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation test of a mean difference ``d`` (one value per episode) against zero."""
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(reps, len(d)))
    return float((np.sum(np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / (reps + 1))


def paired(a, b):
    """Mean per-episode difference (b - a) on the episodes both played (same seed and robot), with the exact McNemar
    test of the success difference."""
    ia = {(e["seed"], e["env"]): e for e in a}
    ib = {(e["seed"], e["env"]): e for e in b}
    keys = sorted(set(ia) & set(ib))
    if not keys:
        return None
    dp = np.array([progress_of(ib[k]) - progress_of(ia[k]) for k in keys])
    dc = np.array([(ib[k]["outcome"] in CONTACTS) - (ia[k]["outcome"] in CONTACTS) for k in keys], dtype=float)
    ds = np.array([(ib[k]["outcome"] == "goal_reached") - (ia[k]["outcome"] == "goal_reached") for k in keys], dtype=float)
    sa = np.array([ia[k]["outcome"] == "goal_reached" for k in keys])
    sb = np.array([ib[k]["outcome"] == "goal_reached" for k in keys])
    return {"episodes": len(keys), "progress_diff": float(dp.mean()), "progress_diff_ci": bootstrap(dp),
            "progress_p": permutation_p(dp),
            "contact_diff": float(dc.mean()), "contact_diff_ci": bootstrap(dc),
            "success_diff": float(ds.mean()), "success_diff_ci": bootstrap(ds), "success_p": mcnemar(sa, sb),
            "discordant": [int(np.sum(sa & ~sb)), int(np.sum(~sa & sb))]}


def per10(m, missing="-"):
    return missing if m["contacts_per_10m"] is None else f"{m['contacts_per_10m']:.1f}"


def sort_key(model):
    return (ORDER.index(model) if model in ORDER else len(ORDER), model)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="logs/bench")
    parser.add_argument("--out", default="logs/bench/report")
    parser.add_argument("--names", default=None, help="JSON file mapping model labels to display names (default: "
                        "protocol.DISPLAY_NAMES).")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = json.load(open(args.names)) if args.names else DISPLAY_NAMES
    cells = load(args.root)
    stats = {"|".join(k): cell_stats(v) for k, v in cells.items()}
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(stats, fh, indent=1)

    # main table: render frames
    rows_md = ["| Model | Setup | Track | Episodes | Success | Pedestrian | Structure | Roadway | Progress | SPL | "
               "Contacts / 10 m |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows_tex = []
    keys = sorted((k for k in cells if k[3] == "render"), key=lambda k: (k[1], ("language", "marker", "goal").index(k[2]),
                                                                            sort_key(k[0])))
    for model, setup, track, frames in keys:
        m = stats["|".join((model, setup, track, frames))]
        name = names.get(model, model)
        pct = lambda key: f"{100 * m[key]:.0f}"
        rows_md.append(f"| {name} | {setup} | {track} | {m['episodes']} | {pct('goal_reached_rate')} | "
                       f"{pct('pedestrian_collision_rate')} | {pct('obstacle_collision_rate')} | {pct('roadway_rate')} | "
                       f"{m['progress']:.2f} | {m['spl']:.2f} | {per10(m)} |")
        rows_tex.append(f"{name} & {setup} & {track} & {m['episodes']} & {pct('goal_reached_rate')} & "
                        f"{pct('pedestrian_collision_rate')} & {pct('obstacle_collision_rate')} & {pct('roadway_rate')} & "
                        f"{m['progress']:.2f} & {m['spl']:.2f} & {per10(m, '--')} \\\\")
    with open(os.path.join(args.out, "main_table.md"), "w") as fh:
        fh.write("\n".join(rows_md) + "\n")
    with open(os.path.join(args.out, "main_table.tex"), "w") as fh:
        fh.write("\n".join(rows_tex) + "\n")
    print("\n".join(rows_md))

    # the paper's table: one row per model and track, the two setups side by side (render frames)
    order = ["idle", "forward", "goal_seeker", "vlmnav_rule", "rl_teacher", "citywalker", "gamescaling-9b-s3",
             "egoactor-8b", "internvla-n1-s2", "internvla-n1-dual", "lightnav-0", "qwen3.5-9b", "qwen3.5-27b",
             "qwen3.8-27b", "qwen3.5-122b", "qwen3.8-flash", "gemma-4-31b", "mimo-embodied-7b", "qwen3.5-9b-vlmnav",
             "qwen3.5-27b-vlmnav", "qwen3.8-27b-vlmnav", "qwen3.5-122b-vlmnav", "qwen3.8-flash-vlmnav",
             "gemma-4-31b-vlmnav", "mimo-embodied-7b-vlmnav", "unifolm-er-1-vlmnav", "embodied-r1.5-vlmnav",
             "hy-embodied-vlmnav"]
    rows = []
    for track in ("language", "marker", "goal"):
        models = sorted({k[0] for k in cells if k[2] == track and k[3] == "render"},
                        key=lambda m: (order.index(m) if m in order else len(order), m))
        if not models:
            continue
        rows.append(f"\\midrule\n\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{track.capitalize()} track}}}} \\\\")
        for model in models:
            cols = []
            for setup in ("sidewalk", "crossing"):
                key = "|".join((model, setup, track, "render"))
                if key not in stats:
                    cols.append(" & ".join(["--"] * 5))
                    continue
                m = stats[key]
                ci = lambda o: "{\\tiny\\,[%.0f,\\,%.0f]}" % tuple(100 * x for x in m[f"{o}_ci"])
                cols.append(" & ".join([f"{100 * m['goal_reached_rate']:.0f}" + ci("goal_reached"),
                                        f"{100 * m['pedestrian_collision_rate']:.0f}" + ci("pedestrian_collision"),
                                        f"{100 * m['obstacle_collision_rate']:.0f}", f"{100 * m['roadway_rate']:.0f}",
                                        f"{m['progress']:.2f}"]))
            rows.append(f"{names.get(model, model)} & {cols[0]} & {cols[1]} \\\\")
    with open(os.path.join(args.out, "paper_main.tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")

    # the appendix table: success and contact rates per tile kind (render frames; each model on its main track)
    kinds = ("sidewalk", "scaffold", "construction", "bottleneck", "crosswalk", "plaza")
    rows = []
    for model in sorted({k[0] for k in cells if k[3] == "render"},
                        key=lambda m: (order.index(m) if m in order else len(order), m)):
        track = "goal" if model in ("rl_teacher", "goal_seeker", "citywalker") else "language"
        eps = [e for setup in ("sidewalk", "crossing") for e in cells.get((model, setup, track, "render"), [])]
        if not eps:
            continue
        cols = []
        for kind in kinds:
            ek = [e for e in eps if e["kind"] == kind]
            sr = sum(e["outcome"] == "goal_reached" for e in ek) / max(len(ek), 1)
            ct = sum(e["outcome"] in CONTACTS for e in ek) / max(len(ek), 1)
            cols.append(f"{100 * sr:.0f} & {100 * ct:.0f}" if ek else "-- & --")
        rows.append(f"{names.get(model, model)} & {track[0].upper()} & " + " & ".join(cols) + " \\\\")
    with open(os.path.join(args.out, "paper_kinds.tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")

    # the appendix table: success and contact rates by difficulty level, both setups pooled (same models and tracks)
    rows = []
    for model in sorted({k[0] for k in cells if k[3] == "render"},
                        key=lambda m: (order.index(m) if m in order else len(order), m)):
        track = "goal" if model in ("rl_teacher", "goal_seeker", "citywalker") else "language"
        eps = [e for setup in ("sidewalk", "crossing") for e in cells.get((model, setup, track, "render"), [])]
        if not eps:
            continue
        cols = []
        for lo, hi in ((1, 3), (4, 7), (8, 10)):
            el = [e for e in eps if lo <= e["level"] <= hi]
            sr = sum(e["outcome"] == "goal_reached" for e in el) / max(len(el), 1)
            ct = sum(e["outcome"] in CONTACTS for e in el) / max(len(el), 1)
            cols.append(f"{100 * sr:.0f} & {100 * ct:.0f}")
        rows.append(f"{names.get(model, model)} & {track[0].upper()} & " + " & ".join(cols) + " \\\\")
    with open(os.path.join(args.out, "paper_levels.tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")

    # paired comparisons: every model against the forward baseline on the same episodes, and Cosmos against renders
    pairs = {}
    for (model, setup, track, frames), eps in cells.items():
        if frames == "cosmos" and (model, setup, track, "render") in cells:
            pairs[f"{model}|{setup}|{track}|cosmos-vs-render"] = paired(cells[(model, setup, track, "render")], eps)
        ref = ("forward", setup, "language", "render")
        if frames == "render" and model != "forward" and ref in cells:
            pairs[f"{model}|{setup}|{track}|vs-forward"] = paired(cells[ref], eps)
    with open(os.path.join(args.out, "paired.json"), "w") as fh:
        json.dump(pairs, fh, indent=1)

    # planned comparisons on the same episodes (rendered frames), each family Holm-adjusted on its own:
    # interface (navigability prompting against named actions, same model), scaffold (a model behind navigability
    # prompting against the same arrows chosen by a fixed rule), against the trivial baselines (walking straight on the
    # language and marker tracks, the blind goal seeker on the goal track), against the specialist
    families = defaultdict(list)  # family -> [(label, setup, track, a key, b key)]
    render = {k for k in cells if k[3] == "render"}
    for model, setup, track, _ in sorted(render):
        if model.endswith("-vlmnav") and (model[: -len("-vlmnav")], setup, track, "render") in render:
            families["interface"].append((f"{names.get(model, model)} vs named actions", setup, track,
                                          (model[: -len("-vlmnav")], setup, track, "render"), (model, setup, track, "render")))
        if model.endswith("-vlmnav") and ("vlmnav_rule", setup, track, "render") in render:
            families["scaffold"].append((f"{names.get(model, model)} vs fixed rule", setup, track,
                                         ("vlmnav_rule", setup, track, "render"), (model, setup, track, "render")))
        if model == "gamescaling-9b-s3" and ("qwen3.5-9b", setup, track, "render") in render:
            families["pretraining"].append((f"{names.get(model, model)} vs Qwen3.5-9B (its base)", setup, track,
                                            ("qwen3.5-9b", setup, track, "render"), (model, setup, track, "render")))
        if model == "internvla-n1-dual" and ("internvla-n1-s2", setup, track, "render") in render:
            families["dual"].append((f"{names.get(model, model)} vs System 2 alone", setup, track,
                                     ("internvla-n1-s2", setup, track, "render"), (model, setup, track, "render")))
        if model in ("idle", "forward", "goal_seeker", "rl_teacher", "vlmnav_rule"):
            continue
        base = ("goal_seeker", setup, "goal", "render") if track == "goal" else ("forward", setup, "language", "render")
        if base in render:
            families["baseline"].append((f"{names.get(model, model)} vs {names.get(base[0], base[0])}", setup, track,
                                         base, (model, setup, track, "render")))
        teacher = ("rl_teacher", setup, "goal", "render")
        if track == "goal" and teacher in render:
            families["specialist"].append((f"{names.get(model, model)} vs privileged policy", setup, track, teacher,
                                           (model, setup, track, "render")))
    comparisons = {}
    for family, specs in families.items():
        results = [paired(cells[a], cells[b]) for *_, a, b in specs]
        adjusted = holm([r["success_p"] for r in results])
        rows = []
        for (label, setup, track, a, b), r, p_adj in zip(specs, results, adjusted):
            comparisons[f"{family}|{label}|{setup}|{track}"] = {**r, "success_p_holm": p_adj, "family_size": len(specs)}
            p_text = fmt_pvalue(p_adj)
            rows.append(f"{label} & {setup} & {track[0].upper()} & {r['episodes']} & "
                        f"{tex_signed(r['success_diff'])} [{tex_signed(r['success_diff_ci'][0])}, "
                        f"{tex_signed(r['success_diff_ci'][1])}] & {tex_signed(r['progress_diff'], 2, 1.0)} & {p_text} \\\\")
        with open(os.path.join(args.out, f"paper_comparisons_{family}.tex"), "w") as fh:
            fh.write("\n".join(rows) + "\n")
    with open(os.path.join(args.out, "comparisons.json"), "w") as fh:
        json.dump(comparisons, fh, indent=1)

    # the paper's realism table: renders and Cosmos transfers on the same episodes, per model and setup; the progress
    # difference with a paired permutation test, Holm-adjusted over the table's rows
    rows = []
    keys = [k for k in sorted((k for k in cells if k[3] == "cosmos"),
                              key=lambda k: (order.index(k[0]) if k[0] in order else len(order), k[1]))
            if (k[0], k[1], k[2], "render") in cells]
    adjusted = holm([pairs[f"{m}|{s_}|{t}|cosmos-vs-render"]["progress_p"] for m, s_, t, _ in keys])
    for (model, setup, track, _), p_adj in zip(keys, adjusted):
        r, c = (stats["|".join((model, setup, track, f))] for f in ("render", "cosmos"))
        d = pairs[f"{model}|{setup}|{track}|cosmos-vs-render"]
        contacts = lambda m: 100 * sum(m[f"{o}_rate"] for o in CONTACTS)
        rows.append(f"{names.get(model, model)} & {setup} & {track} & {r['episodes']} & "
                    f"{100 * r['goal_reached_rate']:.0f} & {contacts(r):.0f} & {r['progress']:.2f} & "
                    f"{100 * c['goal_reached_rate']:.0f} & {contacts(c):.0f} & {c['progress']:.2f} & "
                    f"{tex_signed(d['progress_diff'], 2, 1.0)} [{tex_signed(d['progress_diff_ci'][0], 2, 1.0)}, "
                    f"{tex_signed(d['progress_diff_ci'][1], 2, 1.0)}] & "
                    f"{fmt_pvalue(p_adj)} \\\\")
    if rows:
        with open(os.path.join(args.out, "paper_realism.tex"), "w") as fh:
            fh.write("\n".join(rows) + "\n")

    # figure: outcomes
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seg = [("goal_reached", "goal", "#2a78d6"), ("pedestrian_collision", "pedestrian", "#eb6834"),
           ("obstacle_collision", "structure", "#1baf7a"), ("roadway", "roadway", "#eda100"),
           ("other", "fall / time-out", "#e87ba4")]
    setups = sorted({k[1] for k in keys})
    if not setups:
        return
    fig, axes = plt.subplots(1, len(setups), figsize=(3.6 * len(setups), 0.32 * max(1, len(keys)) + 1.2),
                             squeeze=False, constrained_layout=True)
    for ax, setup in zip(axes[0], setups):
        ks = [k for k in keys if k[1] == setup]
        for y, k in enumerate(ks):
            m = stats["|".join(k)]
            left = 0.0
            for key, _, color in seg:
                w = (m["fall_rate"] + m["time_out_rate"]) if key == "other" else m[f"{key}_rate"]
                if w > 0:
                    ax.barh(y, w, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.0)
                left += w
        ax.set_yticks(range(len(ks)), [f"{names.get(k[0], k[0])} ({k[2]})" for k in ks], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1.0], ["0", "50%", "100%"], fontsize=7)
        ax.set_title(setup, fontsize=9, loc="left")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in seg], [lbl for _, lbl, _ in seg],
               loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    fig.savefig(os.path.join(args.out, "outcomes.pdf"))
    fig.savefig(os.path.join(args.out, "outcomes.png"), dpi=160)


if __name__ == "__main__":
    main()
