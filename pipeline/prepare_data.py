"""Extract downloaded archives, build manifests (CSV: path,label,attack,split,speaker), delete archives.
label: 1 = spoof (positive class), 0 = bona fide.  Paths are relative to DATA.
Usage: python -m pipeline.prepare_data la|itw
"""
import csv, sys, zipfile
from pathlib import Path
from pipeline.common import *


def prep_la():
    z = DATA / "_dl" / "LA.zip"
    man = MANIFESTS / "la_train.csv"
    if (MANIFESTS / "la_eval.csv").exists():
        log("LA manifests exist"); return True
    if not (DATA / "_dl" / "LA.zip.done").exists():
        log("LA.zip not complete yet"); return False
    if not space_ok(8.0, "LA extract"): return False
    with zipfile.ZipFile(z) as zf:
        zf.extractall(DATA / "asvspoof2019")
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    base = DATA / "asvspoof2019" / "LA"
    proto = base / "ASVspoof2019_LA_cm_protocols"
    for split, fn in [("train", "ASVspoof2019.LA.cm.train.trn.txt"), ("dev", "ASVspoof2019.LA.cm.dev.trl.txt"), ("eval", "ASVspoof2019.LA.cm.eval.trl.txt")]:
        rows = []
        for line in (proto / fn).read_text().splitlines():
            spk, utt, _, att, lab = line.split()
            p = f"asvspoof2019/LA/ASVspoof2019_LA_{split}/flac/{utt}.flac"
            rows.append((p, 0 if lab == "bonafide" else 1, "bonafide" if att == "-" else att, split, spk))
        with open(MANIFESTS / f"la_{split}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["path", "label", "attack", "split", "speaker"]); w.writerows(rows)
        log(f"la_{split}: {len(rows)} files")
    z.unlink(); (DATA / "_dl" / "LA.zip.done").unlink()
    return True


def prep_itw():
    z = DATA / "_dl" / "release_in_the_wild.zip"
    if (MANIFESTS / "itw_test.csv").exists():
        log("ITW manifest exists"); return True
    if not (DATA / "_dl" / (z.name + ".done")).exists():
        log("ITW zip not complete yet"); return False
    if not space_ok(9.0, "ITW extract"): return False
    with zipfile.ZipFile(z) as zf:
        zf.extractall(DATA / "itw")
    meta = next((DATA / "itw").rglob("meta.csv"))
    rows = []
    with open(meta, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fn = r["file"]; lab = 0 if r["label"].strip().lower() in ("bona-fide", "bonafide") else 1
            rows.append((str((meta.parent / fn).relative_to(DATA)).replace("\\", "/"), lab, "spoof" if lab else "bonafide", "test", r.get("speaker", "")))
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    with open(MANIFESTS / "itw_test.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", "attack", "split", "speaker"]); w.writerows(rows)
    log(f"itw: {len(rows)} files, spoof={sum(r[1] for r in rows)}")
    z.unlink(); (DATA / "_dl" / (z.name + ".done")).unlink()
    return True


if __name__ == "__main__":
    setup_env()
    for t in sys.argv[1:]:
        {"la": prep_la, "itw": prep_itw}[t]()
