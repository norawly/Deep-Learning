import os, shutil, time, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RUNS, RESULTS, CACHE = ROOT / "data", ROOT / "runs", ROOT / "results", ROOT / "cache"
MANIFESTS = DATA / "manifests"
FFMPEG = ROOT / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
MIN_FREE_GB = 40
SSD_BUDGET_GB = 100
RUNS_BUDGET_GB = 25
SR, CLIP = 16000, 64000


def setup_env():
    """Point every cache inside the project (process-local, not global)."""
    env = {
        "PIP_CACHE_DIR": CACHE / "pip", "HF_HOME": CACHE / "hf", "TORCH_HOME": CACHE / "torch",
        "TMP": CACHE / "tmp", "TEMP": CACHE / "tmp", "MPLCONFIGDIR": CACHE / "mpl",
    }
    for k, v in env.items():
        Path(v).mkdir(parents=True, exist_ok=True)
        os.environ[k] = str(v)
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PATH"] = str(FFMPEG.parent) + os.pathsep + os.environ["PATH"]


def dir_gb(p):
    p = Path(p)
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9 if p.exists() else 0.0


def free_gb():
    return shutil.disk_usage(ROOT).free / 1e9


def space_ok(need_gb=0.0, what=""):
    """True if the step may run: >=MIN_FREE_GB stays free and project <= budget."""
    f, used = free_gb(), dir_gb(ROOT)
    ok = (f - need_gb >= MIN_FREE_GB) and (used + need_gb <= SSD_BUDGET_GB + 0.001)
    if not ok:
        log(f"SPACE CHECK FAILED for {what}: free {f:.1f} GB, project {used:.1f} GB, need {need_gb:.1f} GB")
    return ok


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, p)
