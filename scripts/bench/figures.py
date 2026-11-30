"""Figures of the Sidestep paper from benchmark results (``logs/bench``): head-camera views of every tile type,
renders next to their Cosmos transfers, and the share of outcomes per model.

Usage:
    python scripts/bench/figures.py --root logs/bench --realism logs/bench_realism --out paper/sidestep_bench/supp/figures
"""

import argparse
import glob
import json
import os

import numpy as np

KIND_NAMES = {"sidewalk": "Sidewalk", "scaffold": "Sidewalk shed", "construction": "Construction zone",
              "bottleneck": "Doorway", "crosswalk": "Crosswalk", "plaza": "Plaza"}


def first_frames(root, per_kind=1):
    """The first recorded frame of robots whose episode is on each tile kind (videos of robots 0 and 1)."""
    import imageio.v2 as imageio

    found = {}
    for run in sorted(glob.glob(os.path.join(root, "*", "*"))):
        ep_file = os.path.join(run, "episodes.jsonl")
        if not os.path.exists(ep_file):
            continue
        eps = [json.loads(line) for line in open(ep_file) if line.strip()]
        for robot in range(len(eps)):
            video = os.path.join(run, f"robot_{robot}.mp4")
            if not os.path.exists(video) or robot >= len(eps):
                continue
            kind = eps[robot]["kind"]
            if len(found.setdefault(kind, [])) >= per_kind:
                continue
            try:
                frame = imageio.get_reader(video).get_data(0)
            except Exception:  # noqa: BLE001 -- unreadable (unfinished) video
                continue
            found[kind].append((frame[: frame.shape[0] - 22], eps[robot]["level"]))
    return found


def scenes_figure(root, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = first_frames(root)
    kinds = [k for k in KIND_NAMES if k in frames]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 2.6), constrained_layout=True)
    for ax, kind in zip(axes.flat, kinds):
        image, level = frames[kind][0]
        ax.imshow(image)
        ax.set_title(f"{KIND_NAMES[kind]} (level {level})", fontsize=7, pad=2)
        ax.axis("off")
    for ax in list(axes.flat)[len(kinds):]:
        ax.axis("off")
    fig.savefig(os.path.join(out, "scenes.pdf"), dpi=200)
    fig.savefig(os.path.join(out, "scenes.jpg"), dpi=130)


def cosmos_figure(realism_root, out, rows=3):
    """Renders and the Cosmos transfers the model saw (side-by-side videos of the realism runs)."""
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = []
    for model_dir in sorted(glob.glob(os.path.join(realism_root, "*"))):  # one example per model, sidewalk first
        videos = sorted(glob.glob(os.path.join(model_dir, "*cosmos*", "robot_*.mp4")), key=lambda v: "crossing" in v)
        for video in videos:
            try:
                reader = imageio.get_reader(video)
                n = reader.count_frames()
                frame = reader.get_data(min(n - 1, max(0, n // 2)))
            except Exception:  # noqa: BLE001 -- unfinished video
                continue
            if n < 3:  # (a model that decides rarely records few frames)
                continue
            frame = frame[: frame.shape[0] - 22]
            w = frame.shape[1] // 2
            pairs.append((frame[:, :w], frame[:, w:]))
            break
        if len(pairs) >= rows:
            break
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(4.6, 1.35 * len(pairs)), constrained_layout=True, squeeze=False)
    for r, (render, transfer) in enumerate(pairs):
        for c, (img, title) in enumerate(((render, "render"), (transfer, "Cosmos 3 transfer"))):
            axes[r, c].imshow(img)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(title, fontsize=7, pad=2)
    fig.savefig(os.path.join(out, "cosmos.pdf"), dpi=200)
    fig.savefig(os.path.join(out, "cosmos.jpg"), dpi=130)


# episodes shown in the failure figure: (model, run, recorded robot, row title)
FAILURES = (("../bench_contacts/qwen3.5-27b-vlmnav", "sidewalk-goal-s1", 0, "Qwen3.5-27B\n+ VLMnav (goal)\npedestrian contact"),
            ("qwen3.5-9b", "sidewalk-goal-s1", 1, "Qwen3.5-9B\n(goal track)\nstructure contact"),
            ("qwen3.8-27b", "crossing-language-s1", 0, "Qwen3.8-27B\n(language track)\nroadway"))


def failures_figure(root, out, examples=FAILURES, before=(3.0, 2.0, 1.0, 0.0)):
    """What the model saw 3, 2 and 1 s before its last decision of an episode that failed, and at that decision
    (recorded videos: one frame per decision, the decision's time from ``decisions.jsonl``)."""
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(examples), len(before), figsize=(7.0, 0.86 * len(examples) + 0.2), squeeze=False,
                             gridspec_kw=dict(left=0.17, right=0.995, top=0.93, bottom=0.01, wspace=0.03, hspace=0.06))
    for r, (model, run, env, title) in enumerate(examples):
        d = os.path.join(root, model, run)
        ts = [d_["t"] for d_ in map(json.loads, open(os.path.join(d, "decisions.jsonl"))) if d_["env"] == env]
        reader = imageio.get_reader(os.path.join(d, f"robot_{env}.mp4"))
        n = min(reader.count_frames(), len(ts))
        for c, dt in enumerate(before):
            j = max([i for i in range(n) if ts[i] <= ts[n - 1] - dt] or [0])
            frame = reader.get_data(j)
            axes[r, c].imshow(frame[: frame.shape[0] - 22])  # without the recording's status line
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title("last decision" if dt == 0 else f"\u2212{dt:.0f} s", fontsize=7, pad=2)
        axes[r, 0].text(-0.04, 0.5, title, transform=axes[r, 0].transAxes, fontsize=6.5, ha="right", va="center")
    fig.savefig(os.path.join(out, "failures.pdf"), dpi=220)
    fig.savefig(os.path.join(out, "failures.jpg"), dpi=150)


def vlmnav_figure(rgb_paths, depth_paths, out):
    """What a model sees with navigability prompting (:class:`g1_patrol.bench.controllers.VLMNav`): renders with the
    numbered arrows drawn from their depth (PNG, mm), with the nominal camera pose."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from g1_patrol.bench.controllers import VLMNav

    nav = VLMNav(1, "sidewalk", "language", "http://127.0.0.1:1")
    fig, axes = plt.subplots(1, len(rgb_paths), figsize=(3.45 * len(rgb_paths), 2.05), squeeze=False,
                             gridspec_kw=dict(left=0.005, right=0.995, top=0.99, bottom=0.01, wspace=0.02))
    for ax, rgb, depth in zip(axes[0], rgb_paths, depth_paths):
        free, _ = nav.free_distances(np.asarray(Image.open(depth)).astype(np.float32) / 1000.0)
        image, _ = nav.annotate(Image.open(rgb).convert("RGB"), free)
        ax.imshow(image)
        ax.axis("off")
    fig.savefig(os.path.join(out, "vlmnav.pdf"), dpi=220)
    fig.savefig(os.path.join(out, "vlmnav.jpg"), dpi=150)


def outcomes_figure(results_json, out, names, models, track_of):
    """Stacked shares of episode outcomes per model (render frames), one panel per setup."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats = json.load(open(results_json))
    seg = [("goal_reached", "goal", "#2a78d6"), ("pedestrian_collision", "pedestrian", "#eb6834"),
           ("obstacle_collision", "structure", "#1baf7a"), ("roadway", "roadway", "#eda100"),
           ("other", "fall / time-out", "#e87ba4")]
    present = [m for m in models if any(f"{m}|{s}|{track_of(m)}|render" in stats for s in ("sidewalk", "crossing"))]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.24 * len(present) + 0.9), sharey=True, constrained_layout=True)
    for ax, setup in zip(axes, ("sidewalk", "crossing")):
        ys, labels = [], []
        for y, model in enumerate(present):
            key = f"{model}|{setup}|{track_of(model)}|render"
            if key not in stats:
                continue
            m = stats[key]
            left = 0.0
            for k, _, color in seg:
                w = (m["fall_rate"] + m["time_out_rate"]) if k == "other" else m[f"{k}_rate"]
                if w > 0:
                    ax.barh(y, w, left=left, height=0.66, color=color, edgecolor="white", linewidth=0.8)
                    if w >= 0.12:
                        ax.text(left + w / 2, y, f"{100 * w:.0f}", ha="center", va="center", fontsize=6)
                left += w
            ys.append(y)
            labels.append(names.get(model, model))
        ax.set_yticks(range(len(present)), [names.get(m, m) for m in present], fontsize=7)
        ax.set_ylim(len(present) - 0.5, -0.5)  # first model on top (shared axis: set, not inverted twice)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"], fontsize=6)
        ax.set_title(setup.capitalize(), fontsize=8, loc="left")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in seg], [lbl for _, lbl, _ in seg],
               loc="outside lower center", ncol=5, frameon=False, fontsize=6.5)
    fig.savefig(os.path.join(out, "outcomes.pdf"))
    fig.savefig(os.path.join(out, "outcomes.png"), dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="logs/bench")
    parser.add_argument("--gallery", default="logs/bench_gallery", help="Runs that record every robot (scenes figure).")
    parser.add_argument("--realism", default="logs/bench_realism")
    parser.add_argument("--results", default="logs/bench/report/results.json")
    parser.add_argument("--out", default="paper/sidestep_bench/supp/figures")
    parser.add_argument("--vlmnav_example", nargs="*", default=None,
                        help="Render and depth PNGs (rgb1 depth1 [rgb2 depth2]) for the navigability-prompting figure.")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    scenes_figure(args.gallery if os.path.isdir(args.gallery) else args.root, args.out)
    if args.vlmnav_example:
        vlmnav_figure(args.vlmnav_example[0::2], args.vlmnav_example[1::2], args.out)
    if all(os.path.exists(os.path.join(args.root, m, r, f"robot_{e}.mp4")) for m, r, e, _ in FAILURES):
        failures_figure(args.root, args.out)
    if os.path.isdir(args.realism):
        cosmos_figure(args.realism, args.out)
    if os.path.exists(args.results):
        from g1_patrol.bench.protocol import DISPLAY_NAMES as names
        models = ["rl_teacher", "goal_seeker", "citywalker", "forward", "idle", "vlmnav_rule", "gamescaling-9b-s3",
                  "egoactor-8b", "internvla-n1-s2", "internvla-n1-dual", "lightnav-0", "qwen3.5-9b", "qwen3.5-27b",
                  "qwen3.8-27b", "qwen3.5-122b", "qwen3.8-flash", "gemma-4-31b", "mimo-embodied-7b", "qwen3.5-9b-vlmnav",
                  "qwen3.5-27b-vlmnav", "qwen3.8-27b-vlmnav", "qwen3.5-122b-vlmnav", "qwen3.8-flash-vlmnav",
                  "gemma-4-31b-vlmnav", "mimo-embodied-7b-vlmnav", "unifolm-er-1-vlmnav", "embodied-r1.5-vlmnav",
                  "hy-embodied-vlmnav"]
        track_of = lambda m: "goal" if m in ("rl_teacher", "goal_seeker", "citywalker") else "language"
        outcomes_figure(args.results, args.out, names, models, track_of)
        ped_rate_figure(args.results, args.out, names, models, track_of)
        contacts = os.path.join(os.path.dirname(args.results), "contacts.json")
        if os.path.exists(contacts):
            contacts_figure(contacts, args.out, names, ["idle", "forward", "vlmnav_rule", "qwen3.5-27b-vlmnav",
                                                        "internvla-n1-s2", "rl_teacher"])
        behavior = os.path.join(os.path.dirname(args.results), "behavior.json")
        if os.path.exists(behavior):
            speed_figure(behavior, args.out, names, [m for m in models if m not in ("idle", "forward", "goal_seeker", "vlmnav_rule")],
                         track_of)



def contacts_figure(contacts_json, out, names, panels):
    """Where the pedestrian a robot touched was when the robot last decided before the contact, in the robot's frame
    (forward up, left to the left), per model (both setups pooled), with the head camera's horizontal field of view;
    attentive and distracted pedestrians marked apart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Wedge

    data = json.load(open(contacts_json))
    panels = [m for m in panels if any(k.split("|")[0] == m for k in data)]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.25), sharex=True, sharey=True, squeeze=False,
                             gridspec_kw=dict(left=0.06, right=0.995, top=0.83, bottom=0.27, wspace=0.08))
    for ax, model in zip(axes[0], panels):
        pts, n, seen = [], 0, 0
        for key, st in data.items():
            if key.split("|")[0] == model:
                pts += st["points"]
                n += st["contacts"]
                seen += round(st["in_view"][0] * st["contacts"])
        ax.add_patch(Wedge((0, 0), 6.0, 45, 135, color="#e8e7e2", lw=0))
        ax.add_patch(Circle((0, 0), 0.25, fill=False, color="#52514e", lw=1.0))
        for aware, color, marker, label in ((1, "#2a78d6", "o", "attentive"), (0, "#eb6834", "^", "distracted")):
            xy = [(-p[1], p[0]) for p in pts if p[2] == aware]  # (left to the left, forward up)
            if xy:
                ax.scatter(*zip(*xy), s=10, color=color, marker=marker, lw=0, alpha=0.85, label=label)
        short = {"vlmnav_rule": "Fixed rule", "qwen3.5-27b-vlmnav": "Qwen3.5-27B+VLMnav", "internvla-n1-s2": "InternVLA-N1",
                 "rl_teacher": "Privileged policy"}.get(model, names.get(model, model))
        ax.set_title(f"{short}\nn = {n}, {100 * seen / max(n, 1):.0f}% in view", fontsize=6.5)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-1.5, 4.5)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6, length=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("left (m)", fontsize=6.5)
        ax.set_xticks([-2, 0, 2], ["2", "0", "-2"])
    axes[0, 0].set_ylabel("ahead (m)", fontsize=6.5)
    handles, labels = axes[0, -1].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 0.0),
               markerscale=1.5)
    fig.savefig(os.path.join(out, "contacts.pdf"))
    fig.savefig(os.path.join(out, "contacts.png"), dpi=200)
    plt.close(fig)


def ped_rate_figure(results_json, out, names, models, track_of):
    """Pedestrian contacts per 10 m walked, per model (its main track) and setup, with 95% bootstrap intervals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats = json.load(open(results_json))
    rows = [m for m in models if any(f"{m}|{s}|{track_of(m)}|render" in stats for s in ("sidewalk", "crossing"))
            and m != "idle"]
    height = 0.19 * len(rows) + 0.75
    fig, ax = plt.subplots(figsize=(3.35, height))
    fig.subplots_adjust(left=0.47, right=0.96, top=1 - 0.28 / height, bottom=0.42 / height)
    for k, (setup, color, marker, dy) in enumerate((("sidewalk", "#2a78d6", "o", -0.15), ("crossing", "#eb6834", "s", 0.15))):
        for y, m in enumerate(rows):
            st = stats.get(f"{m}|{setup}|{track_of(m)}|render")
            if st is None or "ped_per10m" not in st:
                continue
            lo, hi = st["ped_per10m_ci"]
            ax.plot([lo, hi], [y + dy] * 2, color=color, lw=1.2, solid_capstyle="round")
            ax.plot(st["ped_per10m"], y + dy, marker=marker, color=color, ms=3.5, ls="none",
                    label=setup.capitalize() if y == 0 else None)
    ax.set_yticks(range(len(rows)), [names.get(m, m) + (" (G)" if track_of(m) == "goal" else "") for m in rows],
                  fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("pedestrian contacts per 10 m walked", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.set_xlim(left=0)
    ax.grid(axis="x", color="#e8e7e2", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.3)
    fig.savefig(os.path.join(out, "ped_rate.pdf"))
    fig.savefig(os.path.join(out, "ped_rate.png"), dpi=200)
    plt.close(fig)


def speed_figure(behavior_json, out, names, models, track_of):
    """Mean commanded forward speed by the distance to the nearest pedestrian (render frames, both setups pooled by
    decision count)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    beh = json.load(open(behavior_json))
    bins = ["0-1m", "1-2m", "2-4m", "4m+"]
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#e34948", "#008300"]
    fig, ax = plt.subplots(figsize=(3.4, 2.7), constrained_layout=True)
    k = 0
    for model in models:
        vals = []
        for b in bins:
            num = den = 0.0
            for setup in ("sidewalk", "crossing"):
                m = beh.get(f"{model}|{setup}|{track_of(model)}")
                if m and m.get(f"vx_ped_{b}") is not None:
                    num += m[f"vx_ped_{b}"] * m["decisions"]
                    den += m["decisions"]
            vals.append(num / den if den else np.nan)
        if np.all(np.isnan(vals)):
            continue
        ax.plot(range(len(bins)), vals, marker="o", ms=4, lw=1.5, color=colors[k % len(colors)],
                label=names.get(model, model))
        k += 1
    ax.set_xticks(range(len(bins)), ["<1", "1-2", "2-4", ">4"], fontsize=7)
    ax.set_xlabel("distance to the nearest pedestrian (m)", fontsize=7)
    ax.set_ylabel("forward command (m/s)", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.set_ylim(0, 1.05)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), fontsize=6, frameon=False, loc="outside lower center", ncol=3)
    fig.savefig(os.path.join(out, "speed.pdf"))
    fig.savefig(os.path.join(out, "speed.png"), dpi=150)


if __name__ == "__main__":
    main()
