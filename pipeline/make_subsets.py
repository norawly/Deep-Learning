"""Build evaluation subsets once: la_eval_sub (10k stratified, used for silence-trim diagnostic and branch weights)
and the robustness set (2000 eval files x {clean, white noise SNR 20/10/5 dB, MP3 64k, Opus 16k, telephone 8 kHz}).
Corrupted copies are written once as 16-bit 4 s wavs and shared by all models."""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd, soundfile as sf
from pipeline.common import *
from pipeline.data import *

CONDS = ["clean", "snr20", "snr10", "snr5", "mp3_64k", "opus_16k", "tel8k"]


def apply(cond, x, rng):
    if cond == "clean": return x
    if cond.startswith("snr"): return add_noise_snr(x, float(cond[3:]), rng)
    if cond == "tel8k": return telephone(x)
    return codec(x, cond)


def work(args):
    i, path, = args
    x = read_clip(str(DATA / path), "center")
    rng = np.random.default_rng(1000 + i)
    for c in CONDS:
        out = DATA / "robust" / c / f"{i:05d}.wav"
        if out.exists(): continue
        out.parent.mkdir(parents=True, exist_ok=True)
        y = np.clip(apply(c, x, rng), -1, 1)
        sf.write(out, y, SR, subtype="PCM_16")
    return i


def main():
    ev = pd.read_csv(MANIFESTS / "la_eval.csv")
    if not (MANIFESTS / "la_eval_sub.csv").exists():
        parts = [ev[ev.label == 0].sample(1550, random_state=0)]
        for a, g in ev[ev.label == 1].groupby("attack"):
            parts.append(g.sample(min(len(g), 650), random_state=0))
        sub = pd.concat(parts).sample(frac=1, random_state=0).reset_index(drop=True)
        sub.to_csv(MANIFESTS / "la_eval_sub.csv", index=False); log(f"la_eval_sub: {len(sub)}")
    sub = pd.read_csv(MANIFESTS / "la_eval_sub.csv")
    if not (MANIFESTS / "robust_clean.csv").exists():
        if not space_ok(2.5, "robust set"): return
        rb = pd.concat([sub[sub.label == 0].head(500), sub[sub.label == 1].head(1500)]).reset_index(drop=True)
        with Pool(4) as p:
            for k, _ in enumerate(p.imap_unordered(work, list(zip(range(len(rb)), rb.path)), chunksize=8)):
                if k % 200 == 0: log(f"robust {k}/{len(rb)}")
        for c in CONDS:
            d = rb.copy(); d["path"] = [f"robust/{c}/{i:05d}.wav" for i in range(len(rb))]
            d.to_csv(MANIFESTS / f"robust_{c}.csv", index=False)
        log("robust set done")


if __name__ == "__main__":
    setup_env(); main()
