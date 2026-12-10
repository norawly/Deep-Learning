"""Unattended second-round training: random search over settings with hard-example re-weighting,
checkpoints, resume and cleanup.  python -m pipeline.nonstop [--hours 24] [--smoke]

Data: ASVspoof2019 LA train + ASVspoof 5 train (parts aa-ac) + FLEURS kk/ru/en (real only).
Selection metric: EER on v2_val (held-out ASVspoof 5 speakers + FLEURS dev). NO test set is used
for selection. In-the-Wild, Codecfake and the author's own probe files stay test-only.
Output: runs/v2/leaderboard.csv, runs/v2/<trial>/{config.json,epochs.csv,best.pt,last.pt}; top-3 weights are kept."""
import argparse, math, random, shutil, tarfile, time, traceback
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from pipeline.common import *
from pipeline.data import *
from pipeline.models import build_model
from pipeline.evaluate import eer_thr, score_df, full_eval

V2 = RUNS / "v2"
A5 = DATA / "asvspoof5"
FL = DATA / "fleurs"
DL = DATA / "_dl"
PARTS = ["flac_T_aa.tar", "flac_T_ab.tar", "flac_T_ac.tar"]
LANGS = ["kk_kz", "ru_ru", "en_us"]
KEEP = 3


# ------------------------------------------------------------------ data preparation
def wait_for(names):
    while True:
        missing = [n for n in names if not (DL / (n + ".done")).exists()]
        if not missing:
            return
        log(f"waiting for downloads: {missing}")
        time.sleep(300)


def extract(archive, dest, flag):
    if flag.exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    log(f"extracting {archive.name}")
    with tarfile.open(archive) as t:
        t.extractall(dest, filter="data")
    flag.write_text("ok")
    archive.unlink()  # free disk space; the .done flag stays


def prepare():
    tr, va = MANIFESTS / "v2_train.csv", MANIFESTS / "v2_val.csv"
    if tr.exists() and va.exists():
        return
    names = PARTS + [f"fleurs_{l}_{s}.tar.gz" for l in LANGS for s in ("train", "dev")]
    wait_for(names)
    for p in PARTS:
        extract(DL / p, A5, A5 / (p + ".extracted"))
    for l in LANGS:
        for s in ("train", "dev"):
            n = f"fleurs_{l}_{s}.tar.gz"
            extract(DL / n, FL / l, FL / l / (s + ".extracted"))
    rows = []
    have = {p.stem: p for p in A5.rglob("*.flac")}
    proto = pd.read_csv(A5 / "ASVspoof5.train.tsv", sep=r"\s+", header=None)
    for spk, fid, attack, key in zip(proto[0], proto[1], proto[7], proto[8]):
        if fid in have:
            rows.append((str(have[fid].relative_to(DATA)).replace("\\", "/"), int(key == "spoof"), attack, spk, "asv5"))
    df = pd.DataFrame(rows, columns=["path", "label", "attack", "speaker", "source"])
    spk = sorted(df.speaker.unique())
    val_spk = set(random.Random(0).sample(spk, max(2, len(spk) // 10)))
    val = df[df.speaker.isin(val_spk)]
    val = pd.concat([g.sample(min(len(g), 2500), random_state=0) for _, g in val.groupby("label")])
    train = [df[~df.speaker.isin(val_spk)]]
    for l in LANGS:
        for s in ("train", "dev"):
            files = sorted((FL / l / s).rglob("*.wav"))
            f = pd.DataFrame(dict(path=[str(p.relative_to(DATA)).replace("\\", "/") for p in files], label=0,
                                  attack="-", speaker=f"fleurs_{l}", source="fleurs"))
            (train.append(f) if s == "train" else None)
            if s == "dev":
                val = pd.concat([val, f.sample(min(len(f), 600), random_state=0)])
    la = load_manifest("la_train")[["path", "label", "attack", "speaker"]].assign(source="la19")
    train = pd.concat(train + [la], ignore_index=True)
    assert val.label.notna().all() and set(val.label) == {0, 1} and (val.source == "asv5").any(), "bad validation set"
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    val.to_csv(va, index=False)
    train.to_csv(tr, index=False)
    log(f"train {len(train)}\n{train.groupby(['source', 'label']).size()}\nval {len(val)}\n{val.groupby(['source', 'label']).size()}")


# ------------------------------------------------------------------ one trial
class Aug(TrainAug):
    """TrainAug plus random loudness (the author's own recordings are very quiet)."""
    def __call__(self, x, rng):
        x = np.clip(np.nan_to_num(super().__call__(x, rng), posinf=0, neginf=0), -10, 10)
        peak = np.abs(x).max() + 1e-9
        return (x * (10 ** (rng.uniform(-30, 0) / 20) / peak)).astype(np.float32)


def random_config(rng, board):
    model = rng.choice(["aasist", "tribranch"])
    cfg = dict(model=str(model),
               lr=float(10 ** rng.uniform(*((-4.4, -3.8) if model == "aasist" else (-3.6, -2.9)))),  # aasist 4e-5..1.6e-4
               p_raw=float(rng.uniform(0.3, 0.9)), p_codec=float(rng.uniform(0.2, 0.6)),
               mix_asv5=float(rng.uniform(0.4, 0.7)), mix_fleurs=float(rng.uniform(0.1, 0.3)),
               hard_boost=float(rng.uniform(1.0, 4.0)), seed=int(rng.integers(1_000_000)), init="scratch")
    good = [r for r in board if r["model"] == cfg["model"] and r.get("best") is not None]
    if good and rng.random() < 0.5:  # continue from the best model so far
        cfg["init"] = min(good, key=lambda r: r["best"])["trial"]
        cfg["lr"] *= 0.3
    return cfg


def run_trial(name, cfg, train, val, device, epochs, per_epoch):
    d = V2 / name
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "config.json", cfg)
    torch.manual_seed(cfg["seed"])
    model = build_model(cfg["model"]).to(device)
    if cfg["init"] != "scratch" and (V2 / cfg["init"] / "best.pt").exists():
        model.load_state_dict(torch.load(V2 / cfg["init"] / "best.pt", map_location=device))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    weight = np.ones(len(train), np.float64)  # raised for files the model got wrong
    start, best, hist = 0, None, []
    last = d / "last.pt"
    if last.exists():
        s = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        start, best, hist, weight = s["epoch"], s["best"], s["hist"], s["weight"]
        log(f"[{name}] resumed at epoch {start}")
    share = {"asv5": cfg["mix_asv5"], "fleurs": cfg["mix_fleurs"]}
    share["la19"] = max(0.05, 1 - sum(share.values()))
    batch = 24 if cfg["model"] == "aasist" else 32
    labels, source = train.label.to_numpy(), train.source.to_numpy()
    aug = Aug(cfg["p_raw"], cfg["p_codec"])
    for ep in range(start, epochs):
        t0 = time.time()
        # half of every epoch is real speech, half fake; sources mixed by `share`; hard files more often
        p = np.zeros(len(train))
        for lab in (0, 1):
            srcs = [s for s in share if ((labels == lab) & (source == s)).any()]
            tot = sum(share[s] for s in srcs)
            for s in srcs:
                m = (labels == lab) & (source == s)
                p[m] = 0.5 * share[s] / tot * weight[m] / weight[m].sum()
        rng = np.random.default_rng((cfg["seed"], ep))
        idx = rng.choice(len(train), per_epoch, p=p / p.sum())
        ds = ClipDataset(train.iloc[idx], "random", False, aug, cfg["seed"] + ep)
        dl = make_loader(ds, batch, False, 4, drop_last=True, persistent=False)
        model.train()
        losses, bad_steps = [], 0
        for step, (x, y, i) in enumerate(dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(x)
            each = F.cross_entropy(lg.float(), y, reduction="none")
            opt.zero_grad(set_to_none=True)
            scaler.scale(each.mean()).backward()
            scaler.unscale_(opt)
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)):
                bad_steps += 1
                if bad_steps in (1, 25, 50):
                    log(f"[{name}] non-finite gradient #{bad_steps} at step {step}, loss {each.mean().item():.3f}, scale {scaler.get_scale():.0f}")
                if bad_steps > 100:
                    raise RuntimeError("non-finite gradients")
            scaler.step(opt); scaler.update()
            losses.append(each.mean().item())
            wrong = ((lg[:, 1] > lg[:, 0]).long() != y).cpu().numpy()
            rows = idx[i.numpy()]
            weight[rows] = np.where(wrong, cfg["hard_boost"], 1.0)
            if step % 100 == 0:
                log(f"[{name}] epoch {ep + 1} step {step}/{len(dl)} loss {losses[-1]:.3f}")
        torch.cuda.empty_cache()
        model.eval()
        r = score_df(model, val, device, workers=4)
        eer = eer_thr(val.label.values, r["score"])[0]
        hist.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), val_eer=eer, seconds=time.time() - t0))
        pd.DataFrame(hist).to_csv(d / "epochs.csv", index=False)
        log(f"[{name}] epoch {ep + 1}/{epochs} loss {np.mean(losses):.3f} val_EER {eer * 100:.2f}% ({time.time() - t0:.0f}s)")
        if best is None or eer < best:
            best = eer
            torch.save(model.state_dict(), d / "best.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep + 1, best=best, hist=hist,
                        weight=weight), d / "last.pt.tmp")
        (d / "last.pt.tmp").replace(last)
        if ep >= 1 and best > 0.35:
            log(f"[{name}] hopeless, stopped early")
            break
    last.unlink(missing_ok=True)
    return best


def cleanup(board):
    """Keep weights of the KEEP best trials only; configs and curves of all trials stay."""
    ranked = sorted((r for r in board if r.get("best") is not None), key=lambda r: r["best"])
    for r in board:
        if r not in ranked[:KEEP]:
            for f in ("best.pt", "last.pt"):
                (V2 / r["trial"] / f).unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--per_epoch", type=int, default=24000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    setup_env()
    V2.mkdir(parents=True, exist_ok=True)
    prepare()
    train, val = load_manifest("v2_train"), load_manifest("v2_val")
    device = torch.device("cuda")
    if a.smoke:
        train = pd.concat([g.sample(min(len(g), 100), random_state=0) for _, g in train.groupby(["source", "label"])]).reset_index(drop=True)
        val = val.sample(200, random_state=0)
        for m in ("aasist", "tribranch"):
            cfg = random_config(np.random.default_rng(0), [])
            cfg["model"] = m
            run_trial(f"smoke_{m}", cfg, train, val, device, 1, 320)
            shutil.rmtree(V2 / f"smoke_{m}")
        log("SMOKE OK")
        return
    state = read_json(V2 / "state.json") or {"started": time.time(), "board": [], "current": None}
    while time.time() - state["started"] < a.hours * 3600:
        if not space_ok(2.0, "nonstop trial") or free_gb() < MIN_FREE_GB:
            log("stopping: disk limit")
            break
        if state["current"] is None:
            n = len(state["board"]) + 1
            cfg = random_config(np.random.default_rng((int(state["started"]), n)), state["board"])
            state["current"] = {"trial": f"t{n:03d}", "config": cfg}
            write_json(V2 / "state.json", state)
        name, cfg = state["current"]["trial"], state["current"]["config"]
        log(f"[{name}] {cfg}")
        try:
            best, error = run_trial(name, cfg, train, val, device, a.epochs, a.per_epoch), ""
        except Exception as e:
            traceback.print_exc()
            best, error = None, repr(e)[:300]
            (V2 / name / "last.pt").unlink(missing_ok=True)
        torch.cuda.empty_cache()
        state["board"].append(dict(trial=name, best=best, error=error, **cfg))
        state["current"] = None
        cleanup(state["board"])
        write_json(V2 / "state.json", state)
        pd.DataFrame(state["board"]).sort_values("best").to_csv(V2 / "leaderboard.csv", index=False)
    ranked = sorted((r for r in state["board"] if r.get("best") is not None), key=lambda r: r["best"])
    if ranked:  # winner only: measured on the test sets AFTER selection
        w = ranked[0]
        model = build_model(w["model"]).to(device)
        model.load_state_dict(torch.load(V2 / w["trial"] / "best.pt", map_location=device))
        full_eval(model, "v2_best", device)
    log("NONSTOP FINISHED")


if __name__ == "__main__":
    main()
