"""Autonomous pipeline: python -m pipeline.run_all   (resumable; state in runs/state.json)
Jobs come from pipeline/queue.yaml in priority order. A failed job never stops the queue."""
import subprocess, sys, time, traceback, yaml
from pathlib import Path
from pipeline.common import *

STATE = RUNS / "state.json"
PY = sys.executable


def set_state(st, name, **kw):
    st.setdefault(name, {}).update(kw); write_json(STATE, st)


def run_cmd(cmd, logfile):
    with open(logfile, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== {time.strftime('%F %T')} {' '.join(cmd)}\n"); lf.flush()
        return subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT))


def data_ready(need):
    return all((MANIFESTS / f"{n}.csv").exists() for n in need)


def ensure_data(st):
    """Run prepare/subset steps as soon as their archives are complete (non-blocking: returns what is ready)."""
    for t, flag in (("la", "LA.zip.done"), ("itw", "release_in_the_wild.zip.done")):
        mf = "la_eval" if t == "la" else "itw_test"
        if not (MANIFESTS / f"{mf}.csv").exists() and (DATA / "_dl" / flag).exists():
            log(f"preparing {t}")
            run_cmd([PY, "-m", "pipeline.prepare_data", t], RUNS / "pipeline.log")


def main():
    setup_env()
    RUNS.mkdir(exist_ok=True)
    q = yaml.safe_load((ROOT / "pipeline" / "queue.yaml").read_text(encoding="utf-8"))["jobs"]
    st = read_json(STATE, {})
    log(f"pipeline start: {len(q)} jobs")
    pending = [j for j in q if st.get(j["name"], {}).get("status") not in ("done", "failed")]
    while pending:
        ensure_data(st)
        job = next((j for j in pending if data_ready(j.get("needs", ["la_train", "la_dev"]))), None)
        if job is None:  # waiting for downloads
            log("waiting for data..."); time.sleep(120); continue
        pending.remove(job)
        name = job["name"]
        if not space_ok(2.0, f"job {name}"):
            set_state(st, name, status="skipped", reason="no disk space"); continue
        if dir_gb(RUNS) > RUNS_BUDGET_GB:
            set_state(st, name, status="skipped", reason="runs/ budget exceeded"); continue
        set_state(st, name, status="running", started=time.strftime("%F %T"))
        t0 = time.time(); logf = RUNS / f"{name}.log"
        base = [PY, "-m", "pipeline." + job["module"], "--name", name] + job["args"]
        batch = job.get("batch")
        for attempt in range(2):
            cmd = base + (["--batch", str(batch)] if batch else [])
            rc = run_cmd(cmd, logf)
            if rc == 3 and attempt == 0:  # CUDA OOM: retry once with half the batch
                batch = max(1, (batch or job.get("default_batch", 32)) // 2)
                log(f"{name}: OOM, retry with batch {batch}"); continue
            break
        dur = time.time() - t0
        if rc == 0:
            set_state(st, name, status="done", seconds=round(dur), finished=time.strftime("%F %T"), batch=batch)
        else:
            tail = "".join(open(logf, encoding="utf-8", errors="replace").readlines()[-25:])
            set_state(st, name, status="failed", seconds=round(dur), rc=rc, traceback=tail)
            (RUNS / "failures.log").open("a", encoding="utf-8").write(f"\n=== {name} rc={rc}\n{tail}\n")
        log(f"{name}: {st[name]['status']} in {dur/60:.1f} min")
        try:
            subprocess.call([PY, "-m", "pipeline.report"], stdout=open(RUNS / "report.log", "a"), stderr=subprocess.STDOUT, cwd=str(ROOT))
        except Exception:
            traceback.print_exc()
    log("QUEUE FINISHED")
    subprocess.call([PY, "-m", "pipeline.report", "--final"], cwd=str(ROOT))


if __name__ == "__main__":
    main()
