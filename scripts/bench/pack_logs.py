"""Packs the benchmark's text logs for release: one ``<root>.tar.gz`` per ``logs/bench*`` directory with every run's
``config.json``, ``episodes.jsonl``, ``metrics.json``, ``decisions.jsonl`` and the reports (JSON, JSON lines, TeX,
Markdown). Videos, image dumps and simulator logs are left out, and the repository's absolute path is removed from the
text. ``fetch_logs.py`` restores them under ``logs/``.

    python scripts/bench/pack_logs.py --out /data/sidestep_logs
"""
import argparse
import glob
import io
import os
import tarfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KEEP = (".json", ".jsonl", ".tex", ".md")
SKIP = ("smoke", "tmp", "failed", "contaminated", "pilot")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    prefix = (REPO + os.sep).encode()
    parent = (os.path.dirname(REPO) + os.sep).encode()
    for root in sorted(glob.glob(os.path.join(REPO, "logs", "bench*"))):
        name = os.path.basename(root)
        if any(s in name for s in SKIP) or not os.path.isdir(root):
            continue
        n = size = 0
        with tarfile.open(os.path.join(args.out, name + ".tar.gz"), "w:gz", compresslevel=6) as tar:
            for d, _, files in sorted(os.walk(root)):
                for f in sorted(files):
                    if not f.endswith(KEEP):
                        continue
                    data = open(os.path.join(d, f), "rb").read().replace(prefix, b"").replace(parent, b"")
                    info = tarfile.TarInfo(os.path.relpath(os.path.join(d, f), os.path.join(REPO, "logs")))
                    info.size, info.mtime, info.mode = len(data), int(os.path.getmtime(os.path.join(d, f))), 0o644
                    tar.addfile(info, io.BytesIO(data))
                    n, size = n + 1, size + len(data)
        print(f"{name}: {n} files, {size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
