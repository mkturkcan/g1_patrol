"""Downloads the released benchmark logs (https://huggingface.co/datasets/mehmetkeremturkcan/sidestep-logs) into
``logs/``, so that the analysis scripts run without the simulator.

    python scripts/bench/fetch_logs.py                 # every archive (about 1 GB unpacked)
    python scripts/bench/fetch_logs.py bench_test bench_planner
"""
import os
import sys
import tarfile

from huggingface_hub import list_repo_files, hf_hub_download

REPO_ID = "mehmetkeremturkcan/sidestep-logs"
LOGS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")


def main():
    want = set(sys.argv[1:])
    os.makedirs(LOGS, exist_ok=True)
    for name in sorted(list_repo_files(REPO_ID, repo_type="dataset")):
        if not name.endswith(".tar.gz") or (want and name[:-7] not in want):
            continue
        path = hf_hub_download(REPO_ID, name, repo_type="dataset")
        with tarfile.open(path) as tar:
            tar.extractall(LOGS, filter="data")
        print("unpacked", name, flush=True)


if __name__ == "__main__":
    main()
