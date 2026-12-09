"""Scoring, metrics, full test-suite evaluation of a trained model.
Metrics: EER (main), PR-AUC, ROC-AUC, F1/precision/recall/FPR at the DEV-EER threshold (spoof = positive class)."""
import gzip, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_curve, average_precision_score, roc_auc_score, precision_recall_fscore_support
from pipeline.common import *
from pipeline.data import *


def eer_thr(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def metrics_at(y, s, thr):
    y, s = np.asarray(y), np.asarray(s)
    e, _ = eer_thr(y, s)
    pred = (s >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", pos_label=1, zero_division=0)
    neg = (y == 0).sum()
    return dict(n=int(len(y)), n_spoof=int(y.sum()), eer=e, pr_auc=float(average_precision_score(y, s)),
                roc_auc=float(roc_auc_score(y, s)), f1=float(f1), precision=float(p), recall=float(r),
                fpr=float(((pred == 1) & (y == 0)).sum() / max(neg, 1)), threshold=float(thr))


@torch.no_grad()
def score_df(model, df, device, trim=False, bs=64, workers=4):
    """Returns dict(score, [w (N,3)]) in df order. Center crop 4 s."""
    ds = ClipDataset(df, "center", trim)
    dl = make_loader(ds, bs, False, workers, persistent=False)
    model.eval()
    sc, ws = [], []
    use_w = hasattr(model, "gate") and model.gate is not None
    for x, y, i in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x.to(device, non_blocking=True), extra=True) if use_w else model(x.to(device, non_blocking=True))
        lg, ex = (out if use_w else (out, None))
        sc.append((lg[:, 1] - lg[:, 0]).float().cpu())
        if use_w:
            ws.append(ex["w"].float().cpu())
    res = dict(score=torch.cat(sc).numpy())
    if ws:
        res["w"] = torch.cat(ws).numpy()
    return res


def latency(model, device):
    x = torch.randn(1, CLIP)
    out = {}
    m = model.to("cpu").eval()
    torch.set_num_threads(4)
    with torch.no_grad():
        for _ in range(3): m(x)
        t = []
        for _ in range(15):
            t0 = time.perf_counter(); m(x); t.append(time.perf_counter() - t0)
    out["latency_cpu_ms"] = float(np.median(t) * 1000); out["cpu_threads"] = 4
    if torch.cuda.is_available():
        m = model.to(device).eval(); xg = x.to(device)
        with torch.no_grad():
            for _ in range(10): m(xg)
            torch.cuda.synchronize(); t = []
            for _ in range(50):
                t0 = time.perf_counter(); m(xg); torch.cuda.synchronize(); t.append(time.perf_counter() - t0)
        out["latency_gpu_ms"] = float(np.median(t) * 1000)
    return out


def test_registry():
    """name -> (manifest name, trim). Only those whose manifest exists."""
    reg = {"la_eval": ("la_eval", False), "la_eval_sub": ("la_eval_sub", False), "la_eval_sub_trim": ("la_eval_sub", True),
           "itw": ("itw_test", False)}
    for p in sorted(MANIFESTS.glob("codecfake_*.csv")):
        reg[p.stem] = (p.stem, False)
    for p in sorted(MANIFESTS.glob("robust_*.csv")):
        reg[p.stem] = (p.stem, False)
    return {k: v for k, v in reg.items() if (MANIFESTS / f"{v[0]}.csv").exists()}


def full_eval(model, name, device, smoke=False, workers=4, tests=None):
    out_dir = RESULTS / "runs" / name; out_dir.mkdir(parents=True, exist_ok=True)
    sc_dir = RESULTS / "scores" / name; sc_dir.mkdir(parents=True, exist_ok=True)
    cap = (lambda d: d.sample(min(len(d), 200), random_state=0)) if smoke else (lambda d: d)
    dev = cap(load_manifest("la_dev"))
    r = score_df(model, dev, device, workers=workers)
    _, thr = eer_thr(dev["label"].values, r["score"])
    res = dict(name=name, params=int(sum(p.numel() for p in model.parameters()) or sum(b.numel() for n, b in model.named_buffers() if n.split(".")[-1] in ("w_b","w_s","mu_b","mu_s","var_b","var_s"))), dev_threshold=thr,
               dev=metrics_at(dev["label"].values, r["score"], thr), tests={})
    for tname, (mname, trim) in test_registry().items():
        if tests and tname not in tests: continue
        df = cap(load_manifest(mname))
        t0 = time.time()
        try:
            r = score_df(model, df, device, trim=trim, workers=workers)
        except Exception as e:
            log(f"[{name}] test {tname} FAILED: {e!r}"); res["tests"][tname] = {"error": repr(e)}; continue
        m = metrics_at(df["label"].values, r["score"], thr)
        m["seconds"] = time.time() - t0
        if "w" in r:
            w = r["w"]; m["mean_branch_w"] = w.mean(0).tolist()
            m["branch_w_by_attack"] = {a: w[(df["attack"] == a).values].mean(0).tolist() for a in df["attack"].unique()}
        res["tests"][tname] = m
        o = df[["path", "label", "attack"]].copy(); o["score"] = r["score"]
        if "w" in r:
            o[["wA", "wB", "wC"]] = r["w"]
        o.to_csv(sc_dir / f"{tname}.csv.gz", index=False)
        log(f"[{name}] {tname}: EER {m['eer']*100:.2f}%  PR-AUC {m['pr_auc']:.3f}  F1 {m['f1']:.3f}  ({m['seconds']:.0f}s)")
    res.update(latency(model, device))
    write_json(out_dir / "metrics.json", res)
    return res
