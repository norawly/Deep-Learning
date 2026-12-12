"""Resumable downloader with free-space budget checks. Runs as a separate background process.
Usage: python -m pipeline.download [name ...]   (default: all)
Archives are stored in data/_dl, extracted by pipeline/prepare_data.py and deleted after verification.
"""
import hashlib, json, os, shutil, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "data" / "_dl"
MIN_FREE_GB = 40
BUDGET_GB = 100

FILES = {
    "LA.zip": dict(url="https://datashare.ed.ac.uk/server/api/core/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/content", size=7640952520, md5=None),
    "release_in_the_wild.zip": dict(url="https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip", size=8161489023, md5=None),
    "C1.zip": dict(url="https://zenodo.org/records/11169781/files/C1.zip?download=1", size=None, md5="978bdf4344c0ecc7c5a938ded175114c"),
    "C2.zip": dict(url="https://zenodo.org/records/11169781/files/C2.zip?download=1", size=None, md5="cac60db109961ca4746a5da91d495db6"),
    "C3.zip": dict(url="https://zenodo.org/records/11169781/files/C3.zip?download=1", size=None, md5="fb3b4f82a0dff14e2f67d74dc5a21865"),
}


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def dir_gb(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / 1e9


def remote_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def md5_of(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


import threading, concurrent.futures as cf
CHUNK = 32 * 1024 * 1024
NCONN = 8


def parallel_fetch(url, dst, size, name):
    """Multi-connection ranged download; per-chunk completion persisted in <dst>.parts for resume."""
    parts_f = Path(str(dst) + ".parts")
    done = set(json.loads(parts_f.read_text())) if parts_f.exists() and dst.exists() else set()
    if not dst.exists() or dst.stat().st_size != size:
        with open(dst, "wb") as f: f.truncate(size)
        done = set()
    nchunks = (size + CHUNK - 1) // CHUNK
    lock = threading.Lock(); t0 = [time.time()]; got = [len(done) * CHUNK]

    def work(i):
        a, b = i * CHUNK, min(size, (i + 1) * CHUNK) - 1
        for attempt in range(20):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "dl-client"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206 and not (a == 0 and b == size - 1):
                        raise IOError(f"no range support: {r.status}")
                    data = r.read()
                if len(data) != b - a + 1: raise IOError("short read")
                with lock:
                    with open(dst, "r+b") as f:
                        f.seek(a); f.write(data)
                    done.add(i); parts_f.write_text(json.dumps(sorted(done)))
                    got[0] += len(data)
                return
            except Exception as e:
                log(f"{name}: chunk {i} err {e!r} retry {attempt}"); time.sleep(5 + attempt * 2)
        raise IOError(f"chunk {i} failed")

    todo = [i for i in range(nchunks) if i not in done]
    last = [time.time()]
    with cf.ThreadPoolExecutor(NCONN) as ex:
        futs = [ex.submit(work, i) for i in todo]
        for fu in cf.as_completed(futs):
            try: fu.result()
            except Exception as e: log(f"{name}: {e!r}")
            if time.time() - last[0] > 60:
                last[0] = time.time()
                log(f"{name}: {got[0]/1e9:.2f}/{size/1e9:.2f} GB, {got[0]/(time.time()-t0[0]+1e-9)/1e6:.1f} MB/s avg-from-start")
    if len(done) == nchunks:
        if parts_f.exists(): parts_f.unlink()
        return True
    return False


def fetch(name, meta):
    dst = DL / name
    done_flag = DL / (name + ".done")
    if done_flag.exists():
        log(f"{name}: already done"); return True
    size = meta["size"] or remote_size(meta["url"])
    have = dst.stat().st_size if dst.exists() else 0
    need_gb = (size - have) / 1e9
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    used = dir_gb(ROOT / "data") if (ROOT / "data").exists() else 0
    # extraction roughly doubles footprint transiently: require 2x size of headroom
    if free_gb - 2 * need_gb < MIN_FREE_GB or used + 2 * size / 1e9 > BUDGET_GB:
        log(f"{name}: SKIPPED, not enough space (free {free_gb:.0f} GB, need ~{2*need_gb:.0f}, used {used:.0f})"); return False
    if not parallel_fetch(meta["url"], dst, size, name) or dst.stat().st_size != size:
        log(f"{name}: INCOMPLETE"); return False
    if meta["md5"]:
        m = md5_of(dst)
        if m != meta["md5"]:
            log(f"{name}: MD5 MISMATCH {m}"); dst.unlink(); return False
        log(f"{name}: md5 ok")
    done_flag.write_text(json.dumps({"size": size, "time": time.time()}))
    log(f"{name}: done"); return True


if __name__ == "__main__":
    DL.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(FILES)
    for n in names:
        try:
            fetch(n, FILES[n])
        except Exception as e:
            log(f"{n}: FAILED {e!r}")
