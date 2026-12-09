"""Codecfake test part 1 (Zenodo 11169781), conditions C1..C3: fetch only a stratified SAMPLE of files by HTTP range requests
(1500 real + 1500 fake per condition) instead of the 4-6 GB archives. Test-only data.  python -m pipeline.get_codecfake"""
import concurrent.futures as cf, csv, re, struct, sys, time, zipfile, zlib
import numpy as np
from pipeline.common import *
from pipeline.rangezip import RangeFile

REC = "https://zenodo.org/records/11169781/files/{}.zip?download=1"
N_PER_CLASS = 1500


def fetch_member(url, info):
    hdr = 30 + len(info.filename.encode()) + 512
    a = info.header_offset
    for attempt in range(10):
        try:
            import urllib.request
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{a + hdr + info.compress_size}", "User-Agent": "dl-client"})
            with urllib.request.urlopen(req, timeout=120) as r: blob = r.read()
            fnlen, exlen = struct.unpack("<HH", blob[26:30])
            data = blob[30 + fnlen + exlen: 30 + fnlen + exlen + info.compress_size]
            if info.compress_type == zipfile.ZIP_DEFLATED: data = zlib.decompressobj(-15).decompress(data)
            if len(data) != info.file_size: raise IOError("size mismatch")
            return data
        except Exception as e:
            time.sleep(min(90, 5 + attempt * 10))
    raise IOError("fetch failed " + info.filename)


def main():
    setup_env(); MANIFESTS.mkdir(parents=True, exist_ok=True)
    for c in ("C1", "C2", "C3"):
        if (MANIFESTS / f"codecfake_{c}.csv").exists(): log(f"{c}: done"); continue
        if not space_ok(1.5, f"codecfake {c}"): continue
        url = REC.format(c); log(f"{c}: reading index")
        zf = zipfile.ZipFile(RangeFile(url))
        inf = [i for i in zf.infolist() if i.filename.endswith(".wav")]
        isf = lambda i: re.match(r".*/F\d\d_", i.filename) is not None
        rs = np.random.RandomState(0)
        real = [inf[k] for k in rs.choice([k for k, i in enumerate(inf) if not isf(i)], N_PER_CLASS, replace=False)]
        fake = [inf[k] for k in rs.choice([k for k, i in enumerate(inf) if isf(i)], N_PER_CLASS, replace=False)]
        out = DATA / "codecfake" / c; out.mkdir(parents=True, exist_ok=True)
        todo = real + fake
        def job(i):
            p = out / i.filename.split("/")[-1]
            try:
                if not p.exists(): p.write_bytes(fetch_member(url, i))
                return i
            except Exception as e:
                log(f"skip {i.filename}: {e!r}"); return None
        t0 = time.time()
        with cf.ThreadPoolExecutor(6) as ex:
            for k, _ in enumerate(ex.map(job, todo)):
                if k % 300 == 0: log(f"{c}: {k}/{len(todo)} files, {time.time()-t0:.0f}s")
        todo = [i for i in todo if (out / i.filename.split('/')[-1]).exists()]
        rows = [(f"codecfake/{c}/{i.filename.split('/')[-1]}", 1 if isf(i) else 0, re.match(r".*/(F\d\d)_", i.filename).group(1) if isf(i) else "bonafide", "test", "") for i in todo]
        with open(MANIFESTS / f"codecfake_{c}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["path", "label", "attack", "split", "speaker"]); w.writerows(rows)
        log(f"{c}: manifest written ({len(rows)} files)")


if __name__ == "__main__":
    main()
