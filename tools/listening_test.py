"""Human listening test: 40 random In-the-Wild files (20 real / 20 fake), one by one. Answer r (real) or f (fake).
python tools\listening_test.py        -> results/human_test.csv and accuracy at the end."""
import csv, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
ROOT = Path(__file__).resolve().parents[1]
try:
    import sounddevice as sd
except ImportError:
    sd = None
import winsound, tempfile

df = pd.read_csv(ROOT / "data" / "manifests" / "itw_test.csv")
rs = random.Random(int(time.time()))
sel = pd.concat([df[df.label == 0].sample(20, random_state=rs.randint(0, 10**6)), df[df.label == 1].sample(20, random_state=rs.randint(0, 10**6))]).sample(frac=1, random_state=rs.randint(0, 10**6))
out = ROOT / "results" / "human_test.csv"; rows = []; correct = 0
tmp = Path(tempfile.gettempdir()) / "lt_clip.wav"
for k, (_, r) in enumerate(sel.iterrows(), 1):
    x, sr = sf.read(ROOT / "data" / r.path, dtype="int16")
    sf.write(tmp, x[: sr * 8], sr, subtype="PCM_16")
    while True:
        winsound.PlaySound(str(tmp), winsound.SND_FILENAME)
        a = input(f"[{k}/40] r = real, f = fake, p = replay: ").strip().lower()
        if a in ("r", "f"): break
    ok = (a == "f") == bool(r.label); correct += ok
    rows.append(dict(path=r.path, truth="fake" if r.label else "real", answer="fake" if a == "f" else "real", correct=int(ok)))
pd.DataFrame(rows).to_csv(out, index=False)
print(f"Accuracy: {correct}/40 = {correct/40:.1%}. Saved {out}")
