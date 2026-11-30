"""Run benchmark jobs with a per-GPU concurrency limit; skips jobs whose metrics.json exists (resumable).

usage: python scripts/bench/sched.py <jobs file> [slots per GPU]  (job files: scripts/bench/cvpr_jobs.py)

jobs file: one JSON object per line: {"name": ..., "gpu": int, "args": [...run.py or run_policy.py args...],
"script": "run.py" | "run_policy.py", "out": <out dir>}
"""
import json
import os
import subprocess
import sys
import time

jobs_file, per_gpu = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
env = dict(os.environ, PYTHONPATH=f"{REPO}/src", PYTHONUNBUFFERED="1")
jobs = [json.loads(l) for l in open(jobs_file) if l.strip() and not l.startswith("#")]
pending = [j for j in jobs if not os.path.exists(os.path.join(j["out"], "metrics.json"))]
running = []  # (job, proc)
print(f"[sched] {len(pending)} of {len(jobs)} jobs to run", flush=True)
while pending or running:
    for j, p in list(running):
        if p.poll() is not None:
            running.remove((j, p))
            ok = os.path.exists(os.path.join(j["out"], "metrics.json"))
            print(f"[sched] {time.strftime('%H:%M:%S')} done {j['name']} (exit {p.returncode}, {'ok' if ok else 'NO METRICS'})",
                  flush=True)
    for j in list(pending):
        if sum(1 for r, _ in running if r["gpu"] == j["gpu"]) >= j.get("slots", per_gpu):
            continue
        g = j["gpu"]
        cmd = ["python", f"scripts/bench/{j.get('script', 'run.py')}", *j["args"], "--out", j["out"],
               "--device", f"cuda:{g}", f"--kit_args=--/renderer/multiGpu/activeCudaGpus={g},", "physics=isaacsim_physx"]
        os.makedirs(j["out"], exist_ok=True)
        log = open(j["out"] + ".log", "w")
        p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        running.append((j, p))
        pending.remove(j)
        print(f"[sched] {time.strftime('%H:%M:%S')} start {j['name']} on GPU {g} (pid {p.pid})", flush=True)
        time.sleep(20)  # stagger Isaac start-ups
    time.sleep(10)
print("[sched] ALL DONE", flush=True)
