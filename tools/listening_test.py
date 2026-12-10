"""Human listening test: 40 random In-the-Wild files (20 real / 20 fake), one by one. Answer r (real), f (fake) or n (no speech in the clip).
python tools\listening_test.py        -> results/human_test.csv and accuracy at the end."""
import csv, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
ROOT = Path(__file__).resolve().parents[1]
try:
    import sounddevice as sd
except ImportError:
    sd = None
import subprocess, tempfile


def play(path):
    """Play a wav through Windows' System.Media.SoundPlayer (more reliable than winsound with virtual audio devices)."""
    subprocess.run(["powershell", "-NoProfile", "-Command", f"(New-Object Media.SoundPlayer '{path}').PlaySync()"], check=True)


df = pd.read_csv(ROOT / "data" / "manifests" / "itw_test.csv")
rs = random.Random(int(time.time()))
sel = pd.concat([df[df.label == 0].sample(20, random_state=rs.randint(0, 10**6)), df[df.label == 1].sample(20, random_state=rs.randint(0, 10**6))]).sample(frac=1, random_state=rs.randint(0, 10**6))
out = ROOT / "results" / "human_test.csv"; rows = []; correct = 0
tmp = Path(tempfile.gettempdir()) / "lt_clip.wav"
for k, (_, r) in enumerate(sel.iterrows(), 1):
    x, sr = sf.read(ROOT / "data" / r.path, dtype="float32")  # float -> PCM_16 on write (reading float wav as int16 gave all zeros)
    x = x[: sr * 8]
    assert np.abs(x).max() > 0, "silent clip"
    sf.write(tmp, x, sr, subtype="PCM_16")
    while True:
        play(tmp)
        a = input(f"[{k}/40] r = real, f = fake, n = no speech/voice in clip, p = replay: ").strip().lower()
        if a in ("r", "f", "n"): break
    if a == "n":  # no speech to judge: recorded, excluded from accuracy
        rows.append(dict(path=r.path, truth="fake" if r.label else "real", answer="no_speech", correct=""))
        continue
    ok = (a == "f") == bool(r.label); correct += ok
    rows.append(dict(path=r.path, truth="fake" if r.label else "real", answer="fake" if a == "f" else "real", correct=int(ok)))
pd.DataFrame(rows).to_csv(out, index=False)
n_none = sum(r["answer"] == "no_speech" for r in rows); n_ans = len(rows) - n_none
print(f"Accuracy: {correct}/{n_ans} = {correct/max(n_ans,1):.1%} (no speech: {n_none} of {len(rows)} clips, excluded). Saved {out}")
