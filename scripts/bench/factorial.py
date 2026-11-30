"""Main effects of the predictive interface's components from the fractional factorial runs (labels
``<model>_f<ABCDEF bits>``, see the design in ``scripts/bench`` job generators): for each outcome and component, the
difference in the outcome's rate between the runs with and without the component, computed within each scenario (seed,
robot, setup; every scenario is run under all configurations) and averaged over scenarios; 95% intervals and p-values
from the scenario-level differences (t distribution), Holm-adjusted over the components within each outcome. With a
balanced resolution IV design, a main effect equals the coefficient of a linear probability model with scenario fixed
effects and is not aliased with two-factor interactions.

Usage:
    python scripts/bench/factorial.py --root logs/bench_fact [--by model|setup] [--models ...] [--json out.json]
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import holm, load  # noqa: E402

FACTORS = ("prompt", "rate", "anticipation", "clearance", "map", "moves")
OUTCOMES = ("goal_reached", "pedestrian_collision", "obstacle_collision", "roadway", "time_out")


def _clustered(contrasts: dict, cluster) -> np.ndarray:
    """Within-scenario contrasts {scenario: value}, averaged within clusters (e.g. the two models' plays of one
    episode) when ``cluster`` (scenario -> key) is given, so that intervals are over independent units."""
    if cluster is None:
        return np.array(list(contrasts.values()))
    groups = defaultdict(list)
    for scn, v in contrasts.items():
        groups[cluster(scn)].append(v)
    return np.array([np.mean(v) for v in groups.values()])


def effects(rows: list[dict], outcomes=OUTCOMES, cluster=None) -> dict:
    """rows: one per episode with ``scenario``, ``bits`` (6 ints) and ``outcome``. A component's effect is the
    difference between its on and off runs within each scenario; ``cluster`` (scenario -> key) averages the scenarios
    of a cluster before the t-interval (the same episode played by several models)."""
    by_scn = defaultdict(list)
    for r in rows:
        by_scn[r["scenario"]].append(r)
    result = {}
    for o in outcomes:
        res, ps = [], []
        for k, name in enumerate(FACTORS):
            d = {}
            for scn, runs in by_scn.items():
                on = [r["outcome"] == o for r in runs if r["bits"][k]]
                off = [r["outcome"] == o for r in runs if not r["bits"][k]]
                if on and off:
                    d[scn] = np.mean(on) - np.mean(off)
            if len(d) < 2:  # (a component that does not vary in these runs, e.g. the prompt for the rule picker)
                continue
            d = _clustered(d, cluster)
            m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            t = stats.t.ppf(0.975, len(d) - 1)
            p = 2 * stats.t.sf(abs(m / se), len(d) - 1) if se > 0 else 1.0
            res.append({"factor": name, "effect": float(m), "lo": float(m - t * se), "hi": float(m + t * se),
                        "p": float(p), "scenarios": len(d)})  # ("scenarios": the independent units, clusters if any)
            ps.append(p)
        for r, p_adj in zip(res, holm(ps)):
            r["p_holm"] = float(p_adj)
        result[o] = res
    return result


def glmm_effects(rows: list[dict], outcomes=OUTCOMES, nodes: int = 30, cluster=None, names=FACTORS,
                 covariates=("model", "setup")) -> dict:
    """The analysis plan's model: a logistic regression of each outcome on the six components and the model and setup
    (when they vary), with a normal random intercept per scenario (likelihood by Gauss-Hermite quadrature); each
    component's average marginal effect (the mean over episodes and the random intercept's distribution of the change in
    the outcome's probability when the component is switched on), with delta-method 95% intervals from the numerical
    Hessian and Holm-adjusted p-values over the components. ``cluster(row)`` keys the random intercept (default: the
    row's scenario); ``names`` are the components in ``bits`` and ``covariates`` the row keys entered as fixed effects
    when they vary."""
    from scipy.optimize import minimize
    from scipy.special import expit, logsumexp

    key = cluster or (lambda r: r["scenario"])
    scen = {s: k for k, s in enumerate(sorted({key(r) for r in rows}, key=str))}
    c = np.array([scen[key(r)] for r in rows])
    cols = [np.ones(len(rows))] + [np.array([r["bits"][k] for r in rows], float) for k in range(len(names))]
    for key in covariates:
        levels = sorted({r[key] for r in rows})
        cols += [np.array([r[key] == lv for r in rows], float) for lv in levels[1:]]
    X = np.stack(cols, 1)
    vary = [k for k in range(1, 1 + len(names)) if X[:, k].std() > 0]
    keep = [0] + vary + list(range(1 + len(names), X.shape[1]))
    X = X[:, keep]
    z, wq = np.polynomial.hermite.hermgauss(nodes)
    logw = np.log(wq / np.sqrt(np.pi))
    K = len(scen)

    def nll(theta, y, grad=False):
        b = np.sqrt(2.0) * np.exp(theta[-1]) * z[None, :]
        eta = (X @ theta[:-1])[:, None] + b
        ll = y[:, None] * eta - np.logaddexp(0.0, eta)
        s = np.zeros((K, nodes))
        np.add.at(s, c, ll)
        lik = logsumexp(s + logw[None, :], axis=1)
        if not grad:
            return -float(lik.sum())
        post = np.exp(s + logw[None, :] - lik[:, None])[c]  # (each episode's scenario's posterior over the nodes)
        r = post * (y[:, None] - expit(eta))
        return -float(lik.sum()), -np.concatenate([X.T @ r.sum(1), [(r * b).sum()]])

    def ame(theta, j):
        x1, x0 = X.copy(), X.copy()
        x1[:, j], x0[:, j] = 1.0, 0.0
        b = np.sqrt(2.0) * np.exp(theta[-1]) * z[None, :]
        p1, p0 = expit((x1 @ theta[:-1])[:, None] + b), expit((x0 @ theta[:-1])[:, None] + b)
        return float(((p1 - p0) @ (wq / np.sqrt(np.pi))).mean())

    def hessian(f, x, h=1e-3):
        n = len(x)
        H = np.zeros((n, n))
        for a in range(n):
            for b in range(a, n):
                e_a, e_b = np.eye(n)[a] * h, np.eye(n)[b] * h
                H[a, b] = H[b, a] = (f(x + e_a + e_b) - f(x + e_a - e_b) - f(x - e_a + e_b) + f(x - e_a - e_b)) / (4 * h * h)
        return H

    result = {}
    for o in outcomes:
        y = np.array([r["outcome"] == o for r in rows], float)
        if y.sum() < 5:
            continue
        theta0 = np.zeros(X.shape[1] + 1)
        theta0[0] = np.log((y.mean() + 1e-3) / (1 - y.mean() + 1e-3))
        fit = minimize(nll, theta0, args=(y, True), jac=True, method="BFGS", options={"gtol": 1e-6})
        cov = np.linalg.pinv(hessian(lambda t: nll(t, y), fit.x))
        res, ps = [], []
        for pos, k in enumerate(vary, start=1):
            m = ame(fit.x, pos)
            g = np.array([(ame(fit.x + e, pos) - ame(fit.x - e, pos)) / 2e-4 for e in np.eye(len(fit.x)) * 1e-4])
            se = float(np.sqrt(max(g @ cov @ g, 0.0)))
            p = float(2 * stats.norm.sf(abs(m / se))) if se > 0 else 1.0
            res.append({"factor": names[k - 1], "effect": m, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "p": p,
                        "sigma": float(np.exp(fit.x[-1])),
                        "converged": bool(fit.success or np.abs(fit.jac).max() < 1e-3)})
            ps.append(p)
        for r, p_adj in zip(res, holm(ps)):
            r["p_holm"] = float(p_adj)
        result[o] = res
    return result


ALIASES = [(("prompt", "rate"), ("anticipation", "map")), (("prompt", "anticipation"), ("rate", "map")),
           (("prompt", "map"), ("rate", "anticipation"), ("clearance", "moves")), (("prompt", "clearance"), ("map", "moves")),
           (("prompt", "moves"), ("clearance", "map")), (("rate", "clearance"), ("anticipation", "moves")),
           (("rate", "moves"), ("anticipation", "clearance"))]
"""The seven two-factor interaction alias chains of the design (I = ABCE = BCDF = ADEF): AB = CE, AC = BE,
AE = BC = DF, AD = EF, AF = DE, BD = CF, BF = CD."""


def interactions(rows: list[dict], outcome: str = "goal_reached", cluster=None) -> list[dict]:
    """Each alias chain's estimate (the sum of its aliased interactions), on the scale of the main effects: the
    difference in the outcome's rate between the runs where the chain's first pair of components are both on or both
    off and those where exactly one is, within scenarios; 95% intervals over scenarios (or clusters, as in effects)."""
    idx = {f: k for k, f in enumerate(FACTORS)}
    by_scn = defaultdict(list)
    for r in rows:
        by_scn[r["scenario"]].append(r)
    out = []
    for chain in ALIASES:
        (a, b) = chain[0]
        diffs = {}
        for scn, runs in by_scn.items():
            same = [r["outcome"] == outcome for r in runs if r["bits"][idx[a]] == r["bits"][idx[b]]]
            diff = [r["outcome"] == outcome for r in runs if r["bits"][idx[a]] != r["bits"][idx[b]]]
            if same and diff:
                diffs[scn] = np.mean(same) - np.mean(diff)
        if len(diffs) < 2:
            continue
        x = _clustered(diffs, cluster)
        m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
        t = stats.t.ppf(0.975, len(x) - 1)
        out.append({"chain": " = ".join(f"{u} x {v}" for u, v in chain), "effect": float(m), "lo": float(m - t * se), "hi": float(m + t * se),
                    "p": float(2 * stats.t.sf(abs(m / se), len(x) - 1)) if se > 0 else 1.0})
    for r, p_adj in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = float(p_adj)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="logs/bench_fact")
    parser.add_argument("--by", default=None, choices=(None, "model", "setup"))
    parser.add_argument("--json", default=None)
    parser.add_argument("--models", nargs="+", default=None, help="Only these models (label prefixes before _f).")
    parser.add_argument("--track", default="goal", help="Track of the runs analyzed.")
    args = parser.parse_args()
    rows = []
    for (label, setup, track, frames), eps in load(args.root).items():
        model, _, code = label.rpartition("_f")
        if len(code) != 6 or set(code) - {"0", "1"} or (args.models and model not in args.models) or track != args.track:
            continue
        for e in eps:
            rows.append({"model": model, "setup": setup, "bits": tuple(int(c) for c in code), "outcome": e["outcome"],
                         "scenario": (model, setup, e["seed"], e["env"])})
    groups = {"all": rows} if args.by is None else defaultdict(list)
    if args.by:
        for r in rows:
            groups[r[args.by]].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        configs = len({(r["model"], r["bits"]) for r in rs})
        print(f"\n== {g}: {len(rs)} episodes, {configs} model-configurations, {len({r['scenario'] for r in rs})} scenarios")
        episode = lambda scn: scn[1:]  # noqa: E731 -- (intervals over episodes, which both models play)
        out[g] = effects(rs, cluster=episode)
        print("  two-factor interaction chains (success)")
        for r in interactions(rs, cluster=episode):
            print(f"    {r['chain']:40s} {100 * r['effect']:+5.1f} pp [{100 * r['lo']:+5.1f}, {100 * r['hi']:+5.1f}]"
                  f"  p_holm {r['p_holm']:.3f}")
        for o, res in out[g].items():
            print(f"  {o}")
            for r in res:
                print(f"    {r['factor']:13s} {100 * r['effect']:+5.1f} pp [{100 * r['lo']:+5.1f}, {100 * r['hi']:+5.1f}]"
                      f"  p_holm {r['p_holm']:.3f}")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
