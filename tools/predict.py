"""Check your own audio files with the trained models (demo script).

python tools\predict.py file1.ogg file2.wav ...

For each file and model: score = logit(spoof) - logit(bona fide) on the centre 4 s crop,
compared with that model's threshold chosen on ASVspoof2019 LA dev. score >= threshold -> FAKE.
Also shows how many sliding 4 s windows (hop 2 s) are called fake. A score is NOT a probability.
"""
import sys
from pathlib import Path
import numpy as np, soundfile as sf, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.common import RUNS, RESULTS, SR, CLIP, read_json
from pipeline.data import _to_mono16k, fit_len
from pipeline.models import build_model

MODELS = ["aasist_s0", "tb_s0", "tb_s1", "tb_s2", "tb_aug_s0", "abl_C_s0", "b0_gmm"]


def load(name, dev):
    cfg = read_json(RUNS / name / "run.json", {})
    if "kind" in cfg:
        m = build_model("b0_lr" if cfg["kind"] == "lr" else "b0_gmm")
    else:
        m = build_model(cfg["model"], cfg.get("branches", "ABC"))
    m.load_state_dict(torch.load(RUNS / name / "best.pt", map_location="cpu"))
    thr = read_json(RESULTS / "runs" / name / "metrics.json", {})["dev_threshold"]
    return m.to(dev).eval(), thr


def main(files):
    if not files:
        print(__doc__); return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audio = []
    for f in files:
        x, sr = sf.read(f, dtype="float32", always_2d=False)
        y = _to_mono16k(x, sr)
        starts = range(0, max(len(y) - CLIP, 0) + 1, 2 * SR)
        windows = [fit_len(y[s:s + CLIP], "center") for s in starts]
        audio.append((Path(f).name, len(y) / SR, sr, float(np.abs(y).max()), fit_len(y, "center"), windows))
    for i, (name, dur, sr, peak, _, w) in enumerate(audio, 1):
        print(f"#{i} {name}: {dur:.1f} s, source {sr} Hz, peak {peak:.2f}, windows {len(w)}")
    print()
    for mname in MODELS:
        if not (RUNS / mname / "best.pt").exists():
            continue
        model, thr = load(mname, dev)
        print(f"{mname}  (threshold {thr:+.2f})")
        with torch.no_grad():
            for i, (_, _, _, _, centre, windows) in enumerate(audio, 1):
                xb = torch.from_numpy(np.stack([centre] + windows)).to(dev)
                use_w = getattr(model, "gate", None) is not None
                out = model(xb, extra=True) if use_w else model(xb)
                lg, ex = out if use_w else (out, None)
                s = (lg[:, 1] - lg[:, 0]).float().cpu().numpy()
                line = f"  #{i}: {'FAKE' if s[0] >= thr else 'real'}  score {s[0]:+7.2f}  fake windows {int((s[1:] >= thr).sum())}/{len(windows)}"
                if use_w:
                    wA, wB, wC = ex["w"][0].float().cpu().tolist()
                    line += f"  branch weights wave {wA:.2f} / logmel {wB:.2f} / prosody {wC:.2f}"
                print(line)


if __name__ == "__main__":
    main(sys.argv[1:])
