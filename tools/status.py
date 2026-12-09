"""Live progress monitor.  Usage:  C:\DLCS\.venv\Scripts\python C:\DLCS\tools\status.py   (add -w to refresh every 10 s)
Shows: queue state, current job, epoch progress bar, ETA, dev EER history, GPU, disk, background downloads."""
import json, subprocess, sys, time
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
BAR = 30


def bar(frac):
    n = int(max(0, min(1, frac)) * BAR)
    return "[" + "#" * n + "-" * (BAR - n) + f"] {frac*100:5.1f}%"


def rows(p):
    try:
        return list(csv.DictReader(open(p, encoding="utf-8")))
    except Exception:
        return []


def fmt(s):
    s = int(s); return f"{s//3600}h{(s%3600)//60:02d}m"


def show():
    st = json.loads((RUNS / "state.json").read_text(encoding="utf-8")) if (RUNS / "state.json").exists() else {}
    import yaml
    q = yaml.safe_load((ROOT / "pipeline" / "queue.yaml").read_text(encoding="utf-8"))["jobs"]
    print(time.strftime("=== %Y-%m-%d %H:%M:%S ==="))
    print("QUEUE")
    mark = {"done": "[x]", "running": "[>]", "failed": "[!]", "skipped": "[-]"}
    cur = None
    for j in q:
        s = st.get(j["name"], {})
        print(f"  {mark.get(s.get('status'), '[ ]')} {j['name']:<12} {s.get('status', 'pending'):<8}", f"{s['seconds']//60} min" if s.get("seconds") else "")
        if s.get("status") == "running": cur = j
    if cur:
        name = cur["name"]; run = RUNS / name
        args = cur["args"]; mx = int(args[args.index("--epochs") + 1]) if "--epochs" in args else 1
        ep = rows(run / "epochs.csv"); steps = rows(run / "steps.csv")
        batch = {"aasist": 24}.get(args[args.index("--model") + 1] if "--model" in args else "", 32)
        spe = 25380 // batch
        done_ep = len(ep)
        if steps:
            last = steps[-1]; gstep = int(last["step"]); in_ep = max(0, gstep - (int(last["epoch"]) - 1) * spe)
            print(f"\nCURRENT: {name}  epoch {int(last['epoch'])}/{mx}")
            print("  epoch  ", bar(in_ep / spe), f"step {in_ep}/{spe}")
            sec = float(last["sec"]); print("  loss {}  lr {}  train-acc {}  elapsed {}".format(last["loss"], last["lr"], last["acc"], fmt(sec)))
            if gstep: print("  ETA (all epochs, no early stop):", fmt(sec / gstep * (spe * mx - gstep) + 0))
        if ep:
            print("  dev EER per epoch:", "  ".join(f"{float(r['dev_eer'])*100:.2f}%" for r in ep))
            print("  secs per epoch   :", "  ".join(r["sec"] for r in ep))
        else:
            print("  (no epoch finished yet: first dev EER appears after epoch 1 + dev pass ~3 min)")
        print("  (a dev pass + probe/embedding logs run after each epoch; steps.csv updates every 50 steps)")
    elif all(st.get(j["name"], {}).get("status") in ("done", "failed", "skipped") for j in q):
        print("\nQUEUE FINISHED")
    try:
        g = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader"], text=True).strip()
        print("\nGPU util, mem, temp:", g)
    except Exception:
        pass
    import shutil
    d = shutil.disk_usage(ROOT); print(f"Disk C: free {d.free/1e9:.0f} GB")
    for f, lab in (("codecfake.log", "codecfake download"),):
        p = RUNS / f
        if p.exists():
            l = p.read_text(errors="replace").strip().splitlines()
            if l: print(f"{lab}: {l[-1][-70:]}")
    print("\nLogs: runs\\pipeline.log, runs\\<job>.log ; TensorBoard: tensorboard --logdir runs")


if __name__ == "__main__":
    if "-w" in sys.argv:
        while True:
            print("\033[2J\033[H", end=""); show(); time.sleep(10)
    else:
        show()
