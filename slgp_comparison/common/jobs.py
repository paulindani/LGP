"""Resumable job runner of the SLGP comparison: every job runs pinned to the cores of one worker slot, under a wall-clock limit,
with its peak resident memory (the whole process tree, polled every 2 s) and, for GPU slots, its peak GPU memory (the device's
memory.used above its level at the job's start) recorded.

Each job leaves <rec_dir>/<name>.json: {name, cmd, status ok | timeout | fail | skipped, returncode, wall_seconds,
peak_rss_mb, peak_gpu_mb, cores, gpu, start, end} next to its log <rec_dir>/<name>.log; <name>.lock marks a running job.
Finished jobs are skipped, so a stopped run resumes by running the same script again (delete stale .lock files of a killed
run first); timeout / fail records are kept (they are results: the budget is part of the protocol) and are only retried
with retry_failed. Several runner processes can share one rec_dir (e.g. a second one with extra workers).

A job: dict(name, cmd, deps=(), slots=1 [cores needed], gpu=False, timeout=seconds, env={}); `cmd` may be a callable that
returns the argument list, evaluated when the job starts (e.g. to read a selection made by a dependency).
Workers: a list of dicts {cores: "10,11", gpu: None | int}. A worker takes the first runnable job (deps ok, its slot fits)
in list order.
"""
import json
import os
import subprocess
import threading
import time

import psutil


def _tree_rss(proc):
    try:
        procs = [proc] + proc.children(recursive=True)
    except psutil.Error:
        return 0
    tot = 0
    for p in procs:
        try:
            tot += p.memory_info().rss
        except psutil.Error:
            pass
    return tot


def _gpu_used_mb(gpu):
    """memory.used of one GPU (MB). nvidia-smi's per-process PIDs come from another PID namespace on this machine, so a job's
    GPU memory is measured as the peak of its device's memory.used minus the level at the job's start (the slot owns the GPU;
    XLA_PYTHON_CLIENT_PREALLOCATE=false, so the level follows the job's use)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(gpu)],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return 0


def run_one(job, worker, rec_dir, root):
    cmd = job["cmd"]() if callable(job["cmd"]) else job["cmd"]
    cmd = [str(c) for c in cmd]
    env = {**{k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}, **job.get("env", {})}
    n = len(worker["cores"].split(","))
    env.update({v: str(n) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    env.update({"SLGP_CORES": worker["cores"], "PYTHONUNBUFFERED": "1", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    if worker.get("gpu") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(worker["gpu"])
    rec = {"name": job["name"], "cmd": cmd, "cores": worker["cores"], "gpu": worker.get("gpu"), "timeout": job.get("timeout"),
           "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0, peak_rss, peak_gpu, status = time.time(), 0, 0, "ok"
    gpu0 = _gpu_used_mb(worker["gpu"]) if worker.get("gpu") is not None else 0
    with open(os.path.join(rec_dir, f"{job['name']}.log"), "w") as log:
        p = subprocess.Popen((["taskset", "-c", worker["cores"]] if os.environ.get("SLGP_PIN") == "1" else []) + cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        ps = psutil.Process(p.pid)
        while p.poll() is None:
            peak_rss = max(peak_rss, _tree_rss(ps))
            if worker.get("gpu") is not None:
                peak_gpu = max(peak_gpu, _gpu_used_mb(worker["gpu"]) - gpu0)
            if job.get("timeout") and time.time() - t0 > job["timeout"]:
                status = "timeout"
                os.killpg(p.pid, 15)
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, 9)
                break
            time.sleep(2)
        rc = p.wait()
    if status == "ok" and rc != 0:
        status = "fail"
    rec.update(status=status, returncode=rc, wall_seconds=time.time() - t0, peak_rss_mb=peak_rss / 2**20, peak_gpu_mb=peak_gpu,
               end=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(rec_dir, f"{job['name']}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def run(jobs, workers, rec_dir, root, retry_failed=False, log=print):
    """Run the jobs on the workers until none is left runnable. The queue lives in rec_dir (a record file per finished job,
    a lock file per running one), so several runner processes can share it: a later process with more workers just joins.
    Returns {name: status}."""
    os.makedirs(rec_dir, exist_ok=True)
    names = [j["name"] for j in jobs]
    assert len(set(names)) == len(names), "duplicate job names"
    lock = threading.Lock()
    rec = lambda n: os.path.join(rec_dir, f"{n}.json")  # noqa: E731
    lck = lambda n: os.path.join(rec_dir, f"{n}.lock")  # noqa: E731

    def status(name):
        if os.path.exists(rec(name)):
            s = json.load(open(rec(name)))["status"]
            return "todo" if (retry_failed and s in ("fail", "timeout") and name not in retried) else s
        return "running" if os.path.exists(lck(name)) else "todo"

    retried = set()

    def take(worker):
        with lock:
            pending = False
            for j in jobs:
                st = status(j["name"])
                if st == "running":
                    pending = True
                if st != "todo":
                    continue
                pending = True
                if j.get("slots", 1) > len(worker["cores"].split(",")) or bool(j.get("gpu")) != (worker.get("gpu") is not None):
                    continue
                deps = [status(d) for d in j.get("deps", ())]
                if any(d in ("fail", "timeout", "skipped") for d in deps):
                    json.dump({"name": j["name"], "status": "skipped", "reason": "a dependency did not finish", "wall_seconds": 0,
                               "peak_rss_mb": 0}, open(rec(j["name"]), "w"))
                    log(f"[skip ] {j['name']}: a dependency did not finish")
                    continue
                if not all(d == "ok" for d in deps):
                    continue
                try:
                    os.close(os.open(lck(j["name"]), os.O_CREAT | os.O_EXCL))          # claim it (atomic across processes)
                except FileExistsError:
                    continue
                if os.path.exists(rec(j["name"])) and retry_failed:
                    retried.add(j["name"])
                    os.remove(rec(j["name"]))
                return j
            return "wait" if pending else None

    def worker_loop(w):
        while True:
            j = take(w)
            if j is None:
                return
            if j == "wait":
                time.sleep(10)
                continue
            log(f"[start] {j['name']} on cores {w['cores']}{'' if w.get('gpu') is None else ' gpu %d' % w['gpu']}  {time.strftime('%H:%M:%S')}")
            try:
                r = run_one(j, w, rec_dir, root)
            except Exception as e:  # noqa: BLE001
                r = {"name": j["name"], "status": "fail", "wall_seconds": 0, "peak_rss_mb": 0, "error": repr(e)}
                json.dump(r, open(rec(j["name"]), "w"))
                log(f"[error] {j['name']}: {e!r}")
            finally:
                if os.path.exists(lck(j["name"])):
                    os.remove(lck(j["name"]))
            log(f"[{r['status']:5s}] {j['name']} ({r['wall_seconds']:.0f} s, peak RSS {r['peak_rss_mb']:.0f} MB)")

    threads = [threading.Thread(target=worker_loop, args=(w,)) for w in workers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return {n: status(n) for n in names}


def parse_workers(spec, gpu=False):
    """'10,11 12' -> [{cores: '10,11'}, {cores: '12'}]; with gpu=True, 'g:cores' items, e.g. '2:4,5 3:6,7'."""
    out = []
    for item in spec.split():
        if gpu:
            g, c = item.split(":")
            out.append({"cores": c, "gpu": int(g)})
        else:
            out.append({"cores": item, "gpu": None})
    return out
