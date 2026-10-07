"""Run a list of shell commands on the available GPUs, ONE job per GPU at a time (jobs on the same GPU run sequentially).

A job file holds one job per line: `<name> [after=<job>,<job>...] <shell command>` (blank lines and # comments ignored); a job with
`after=` starts only when those jobs have finished successfully (and is skipped, recorded as failed, if one of them failed); the
dependencies may also be jobs of another queue process that shares --state_dir (a worker waits while any dependency is unfinished). Every GPU gets a worker that takes
the next unclaimed job, runs it with CUDA_VISIBLE_DEVICES set to that GPU, and records <state_dir>/<name>.{log,done,fail}. A job is
claimed by creating <state_dir>/<name>.claim atomically, so several queue processes (e.g. one per job file) can share GPUs only if
they are given disjoint --gpus. Finished jobs (.done) are skipped, so rerunning the same command resumes; --retry_failed reruns .fail.
GPUs: --gpus "0 1 2" or, by default, every GPU nvidia-smi lists (a single GPU works; no GPU = run on the CPU, one job at a time).
Usage: python scripts/gpu_queue.py jobs.txt [--gpus "0 1"] [--state_dir results/queue] [--retry_failed]
"""
import argparse
import os
import subprocess
import threading
import time

p = argparse.ArgumentParser()
p.add_argument("jobs")
p.add_argument("--gpus", default="")
p.add_argument("--state_dir", default="")
p.add_argument("--retry_failed", action="store_true")
args = p.parse_args()


def list_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
        return [g.strip() for g in out.splitlines() if g.strip()]
    except Exception:  # noqa: BLE001
        return []


gpus = args.gpus.split() if args.gpus else (list_gpus() or ["cpu"])
state = args.state_dir or os.path.splitext(args.jobs)[0] + "_state"
os.makedirs(state, exist_ok=True)
jobs = []
for ln in open(args.jobs):
    ln = ln.strip()
    if ln and not ln.startswith("#"):
        name, cmd = ln.split(None, 1)
        deps = []
        if cmd.startswith("after="):
            d, cmd = cmd.split(None, 1)
            deps = [x for x in d[len("after="):].split(",") if x]
        jobs.append((name, deps, cmd))
lock = threading.Lock()


def claim():
    """The next runnable job; None when nothing is left; "wait" when the remaining jobs wait for running ones."""
    with lock:
        waiting = False
        for name, deps, cmd in jobs:
            base = os.path.join(state, name)
            if os.path.exists(base + ".done") or (os.path.exists(base + ".fail") and not args.retry_failed):
                continue
            if any(os.path.exists(os.path.join(state, d) + ".fail") for d in deps):
                open(base + ".fail", "w").write("skipped: a dependency failed\n")
                continue
            if not all(os.path.exists(os.path.join(state, d) + ".done") for d in deps):
                waiting = True                                  # a dependency is still to run (here or in another queue on this state)
                continue
            try:
                fd = os.open(base + ".claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                if os.path.exists(base + ".fail"):
                    os.remove(base + ".fail")
                return name, cmd
            except FileExistsError:
                continue
    return "wait" if waiting else None


def worker(gpu):
    while True:
        j = claim()
        if j is None:
            return
        if j == "wait":
            time.sleep(20)
            continue
        name, cmd = j
        base = os.path.join(state, name)
        env = dict(os.environ)
        if gpu != "cpu":
            env["CUDA_VISIBLE_DEVICES"] = gpu
        t0 = time.time()
        print(f"[queue] {time.strftime('%H:%M:%S')} GPU {gpu}: start {name}", flush=True)
        with open(base + ".log", "w") as lg:
            rc = subprocess.run(cmd, shell=True, env=env, stdout=lg, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        open(base + (".done" if rc == 0 else ".fail"), "w").write(f"gpu {gpu} rc {rc} seconds {time.time() - t0:.0f}\n")
        os.remove(base + ".claim")
        print(f"[queue] {time.strftime('%H:%M:%S')} GPU {gpu}: {'done' if rc == 0 else 'FAILED (rc %d)' % rc} {name} ({time.time() - t0:.0f}s)", flush=True)


ths = [threading.Thread(target=worker, args=(g,)) for g in gpus]
for t in ths:
    t.start()
for t in ths:
    t.join()
print(f"[queue] all jobs of {args.jobs} finished on GPUs {' '.join(gpus)}", flush=True)
