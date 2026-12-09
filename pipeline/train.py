"""Train one neural model with full logging. Resumable (last.pt).
python -m pipeline.train --name tb_s0 --model tribranch --branches ABC --seed 0 [--aug] [--save_epoch_ckpts] [--smoke]
Exit codes: 0 ok, 3 CUDA OOM (run_all retries with half batch), 1 other error."""
import argparse, csv, gzip, importlib.metadata as md, os, platform, random, subprocess, sys, time, traceback
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from pipeline.common import *
from pipeline.data import *
from pipeline.models import build_model, n_params
from pipeline.evaluate import eer_thr, full_eval

PROBE_CSV = RESULTS / "probe_set.csv"


def build_probe(dev):
    """64 fixed dev files: half bona fide, half spoof spread over attacks. Created once, never changed."""
    if PROBE_CSV.exists():
        return pd.read_csv(PROBE_CSV)
    rs = np.random.RandomState(123)
    bona = dev[dev.label == 0].sample(32, random_state=rs)
    sp = dev[dev.label == 1]; atk = sorted(sp.attack.unique()); parts = []
    for k, a in enumerate(atk):
        n = 32 // len(atk) + (1 if k < 32 % len(atk) else 0)
        parts.append(sp[sp.attack == a].sample(n, random_state=rs))
    pr = pd.concat([bona] + parts).reset_index(drop=True)
    PROBE_CSV.parent.mkdir(parents=True, exist_ok=True); pr.to_csv(PROBE_CSV, index=False)
    return pr


def layer_stats(model):
    rows, names = [], []
    for n, p in model.named_parameters():
        g = p.grad
        w = p.detach().float()
        r = [w.mean().item(), w.std().item() if w.numel() > 1 else 0.0, w.norm().item()]
        if g is not None:
            g = g.float(); r += [g.mean().item(), g.std().item() if g.numel() > 1 else 0.0, g.norm().item()]
        else:
            r += [float("nan")] * 3
        rows.append(r); names.append(n)
    return names, np.array(rows, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--branches", default="ABC"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aug", action="store_true"); ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=None); ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--patience", type=int, default=5); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save_epoch_ckpts", action="store_true"); ap.add_argument("--tf_saliency", action="store_true")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--max_train", type=int, default=200); ap.add_argument("--no_eval", action="store_true")
    a = ap.parse_args()
    setup_env()
    run = RUNS / a.name; run.mkdir(parents=True, exist_ok=True)
    for d in ("batch_log", "dev_examples", "probe", "emb", "stats", "ckpt", "tb"):
        (run / d).mkdir(exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = True
    dev_ = torch.device("cuda")
    batch = a.batch or (24 if a.model == "aasist" else 32)
    lr = a.lr or (1e-4 if a.model == "aasist" else 1e-3)

    tr, dv = load_manifest("la_train"), load_manifest("la_dev")
    probe = build_probe(dv)
    if a.smoke:
        tr = tr.sample(a.max_train, random_state=0); dv = pd.concat([dv.sample(150, random_state=0), probe]).drop_duplicates("path")
    model = build_model(a.model, a.branches).to(dev_)
    npar = n_params(model)
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "none"
    cfg = dict(vars(a), batch=batch, lr=lr, params=npar, git_commit=commit, gpu=torch.cuda.get_device_name(0),
               torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(), platform=platform.platform(),
               libs={k: md.version(k) for k in ("numpy", "pandas", "scikit-learn", "soundfile", "torchaudio", "scipy")},
               started=time.strftime("%Y-%m-%d %H:%M:%S"), amp="fp16", loss_weights_bona_spoof=[0.9, 0.1])
    if not (run / "run.json").exists():
        write_json(run / "run.json", cfg)
    log(f"[{a.name}] params={npar:,} batch={batch} lr={lr} train={len(tr)} dev={len(dv)}")

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4 if a.model == "aasist" else 0)
    steps_per_epoch = len(tr) // batch
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.02, 0.5 * (1 + np.cos(np.pi * min(s, total) / total))))
    scaler = torch.amp.GradScaler("cuda")
    cw = torch.tensor([0.9, 0.1], device=dev_)

    start_ep, gstep, best, bad = 0, 0, 1e9, 0
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev_, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_ep, gstep, best, bad = ck["epoch"], ck["gstep"], ck["best"], ck["bad"]
        log(f"[{a.name}] RESUMED from epoch {start_ep}, best EER {best:.4f}")
    st = read_json(run / "status.json", {})
    if st.get("state") in ("finished", "early_stopped"):
        start_ep = a.epochs  # nothing to train
    aug = TrainAug() if a.aug else None
    tr_ds = ClipDataset(tr, "random", False, aug, seed=a.seed)
    tr_dl = make_loader(tr_ds, batch, True, a.workers, drop_last=True)
    dv_ds = ClipDataset(dv, "center"); dv_dl = make_loader(dv_ds, 64, False, a.workers)
    # fixed 2000 dev files for embedding snapshots (t-SNE / UMAP)
    n_emb = min(2000, len(dv)); emb_idx = np.sort(np.random.RandomState(1).choice(len(dv), n_emb, replace=False))
    emb_pos = {j: k for k, j in enumerate(emb_idx)}
    pr_x = torch.stack([torch.from_numpy(read_clip(str(DATA / p), "center")) for p in probe.path]).to(dev_)
    pr_y = probe.label.values

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(str(run / "tb"), purge_step=gstep if start_ep else None)
    new_file = not (run / "steps.csv").exists()
    f_steps = open(run / "steps.csv", "a", newline=""); w_steps = csv.writer(f_steps)
    if new_file: w_steps.writerow(["step", "epoch", "loss", "lr", "acc", "sec"])
    new_file = not (run / "epochs.csv").exists()
    f_ep = open(run / "epochs.csv", "a", newline=""); w_ep = csv.writer(f_ep)
    if new_file: w_ep.writerow(["epoch", "step", "train_loss", "dev_loss", "dev_eer", "dev_thr", "lr", "sec", "best"])

    t_start = time.time(); n_skipped = 0; start_gstep = gstep
    for ep in range(start_ep, a.epochs):
        torch.cuda.empty_cache(); model.train(); tr_ds.set_epoch(ep)
        bl = gzip.open(run / "batch_log" / f"ep_{ep+1:03d}.csv.gz", "wt", newline=""); bw = csv.writer(bl); bw.writerow(["step", "epoch", "path", "label", "loss"])
        snaps, snap_steps = [], []; names = None
        run_loss, run_acc, run_n, ep_loss, ep_n, t0 = 0.0, 0.0, 0, 0.0, 0, time.time()
        for it, (x, y, idx) in enumerate(tr_dl):
            x, y = x.to(dev_, non_blocking=True), y.to(dev_, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(x)
            ce = F.cross_entropy(lg.float(), y, reduction="none")
            loss = (ce * cw[y]).sum() / cw[y].sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gstep += 1
            if gstep % 200 == 0:  # weight / gradient statistics per layer
                names, arr = layer_stats(model); snaps.append(arr); snap_steps.append(gstep)
                for n, r in zip(names, arr):
                    tb.add_scalar(f"w_norm/{n}", r[2], gstep); tb.add_scalar(f"g_norm/{n}", r[5], gstep)
                for n, p in model.named_parameters():
                    tb.add_histogram(f"w/{n}", p.detach().float().cpu().numpy(), gstep)
                    if p.grad is not None and torch.isfinite(p.grad).all():
                        tb.add_histogram(f"g/{n}", p.grad.float().cpu().numpy(), gstep)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gn):
                n_skipped += 1
                if gstep - start_gstep >= 100 and n_skipped >= 0.9 * (gstep - start_gstep):
                    raise RuntimeError(f"non-finite gradients in {n_skipped}/{gstep - start_gstep} steps: model is not training")
            scaler.step(opt); scaler.update(); sched.step()
            cel = ce.detach().cpu().numpy(); ids = idx.numpy()
            for j in range(len(ids)):
                bw.writerow([gstep, ep + 1, tr.path.iloc[ids[j]], int(y[j]), f"{cel[j]:.5f}"])
            run_loss += loss.item() * len(ids); run_acc += (lg.argmax(1) == y).float().sum().item(); run_n += len(ids)
            ep_loss += loss.item() * len(ids); ep_n += len(ids)
            if gstep % 50 == 0:
                cur_lr = opt.param_groups[0]["lr"]
                w_steps.writerow([gstep, ep + 1, f"{run_loss/run_n:.5f}", f"{cur_lr:.3e}", f"{run_acc/run_n:.4f}", f"{time.time()-t_start:.0f}"]); f_steps.flush()
                tb.add_scalar("train/loss", run_loss / run_n, gstep); tb.add_scalar("train/lr", cur_lr, gstep); tb.add_scalar("train/acc", run_acc / run_n, gstep)
                run_loss, run_acc, run_n = 0.0, 0.0, 0
        bl.close()
        if snaps:
            np.savez_compressed(run / "stats" / f"ep_{ep+1:03d}.npz", names=np.array(names), steps=np.array(snap_steps),
                                cols=np.array(["w_mean", "w_std", "w_norm", "g_mean", "g_std", "g_norm"]), data=np.stack(snaps))
        # ---------------- dev pass: loss/score per example, embeddings of 2000 fixed files
        model.eval()
        sc, lo, embs, ws = [], [], {}, []
        with torch.no_grad():
            for x, y, idx in dv_dl:
                with torch.autocast("cuda", dtype=torch.float16):
                    lg, ex = model(x.to(dev_), extra=True)
                yy = y.to(dev_)
                lo.append(F.cross_entropy(lg.float(), yy, reduction="none").cpu()); sc.append((lg[:, 1] - lg[:, 0]).float().cpu())
                if "w" in ex: ws.append(ex["w"].float().cpu())
                for k, j in enumerate(idx.tolist()):
                    if j in emb_pos: embs[j] = ex["emb"][k].float().cpu().numpy()
        sc, lo = torch.cat(sc).numpy(), torch.cat(lo).numpy()
        eer, thr = eer_thr(dv.label.values, sc)
        dev_loss = float(lo.mean())
        de = dv[["path", "label", "attack"]].copy(); de["loss"], de["score"] = lo, sc
        if ws: de[["wA", "wB", "wC"]] = torch.cat(ws).numpy()
        de.to_csv(run / "dev_examples" / f"ep_{ep+1:03d}.csv.gz", index=False)
        ei = np.array(sorted(embs)); np.savez_compressed(run / "emb" / f"ep_{ep+1:03d}.npz", idx=ei, label=dv.label.values[ei], attack=dv.attack.values[ei].astype(str),
                                                         score=sc[ei], emb=np.stack([embs[j] for j in ei]).astype(np.float16))
        # ---------------- probe set: scores, branch weights, embeddings, activations, saliency
        CH = 16
        outs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for k in range(0, len(pr_x), CH):
                outs.append(model(pr_x[k:k + CH], extra=True))
        lg = torch.cat([o[0] for o in outs]); ex = {k: torch.cat([o[1][k] for o in outs]) for k in outs[0][1]}
        pz = dict(epoch=ep + 1, step=gstep, label=pr_y, score=(lg[:, 1] - lg[:, 0]).float().cpu().numpy())
        for k, v in ex.items(): pz[k] = v.float().cpu().numpy().astype(np.float16 if v.ndim > 1 and k != "w" else np.float32)
        sal_t, sal_tf = [], []
        try:
            with torch.backends.cudnn.flags(enabled=False):
                for k in range(0, len(pr_x), CH):
                    xs = pr_x[k:k + CH].clone().requires_grad_(True)
                    lg2, _ = (model(xs, extra=True, keep_grad=True) if a.model == "tribranch" else model(xs, extra=True))
                    (lg2[:, 1] - lg2[:, 0]).sum().backward()
                    sal_t.append(xs.grad.abs().reshape(len(xs), 200, -1).mean(-1).cpu())
                    if a.model == "tribranch" and a.tf_saliency and model.B is not None and model.B.last_mel.grad is not None:
                        sal_tf.append(model.B.last_mel.grad.abs().cpu())
            pz["sal_time"] = torch.cat(sal_t).numpy()
            if sal_tf: pz["sal_tf"] = torch.cat(sal_tf).numpy().astype(np.float16)
        except Exception as e:
            log(f"saliency failed: {e!r}")
        model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        np.savez_compressed(run / "probe" / f"ep_{ep+1:03d}.npz", **pz)
        # ---------------- bookkeeping
        tl = ep_loss / max(ep_n, 1)
        is_best = eer < best
        if is_best:
            best, bad = eer, 0; torch.save(model.state_dict(), run / "best.pt")
        else:
            bad += 1
        w_ep.writerow([ep + 1, gstep, f"{tl:.5f}", f"{dev_loss:.5f}", f"{eer:.5f}", f"{thr:.4f}", f"{opt.param_groups[0]['lr']:.3e}", f"{time.time()-t0:.0f}", int(is_best)]); f_ep.flush()
        tb.add_scalar("dev/eer", eer, ep + 1); tb.add_scalar("dev/loss", dev_loss, ep + 1); tb.add_scalar("train/epoch_loss", tl, ep + 1)
        if a.save_epoch_ckpts: torch.save(model.state_dict(), run / "ckpt" / f"ep_{ep+1:03d}.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep + 1,
                        gstep=gstep, best=best, bad=bad), run / "last.pt")
        write_json(run / "status.json", dict(state="running", epoch=ep + 1, best_eer=best, bad=bad, updated=time.strftime("%H:%M:%S")))
        log(f"[{a.name}] epoch {ep+1}/{a.epochs} loss {tl:.4f} dev_loss {dev_loss:.4f} dev_EER {eer*100:.2f}% best {best*100:.2f}% ({time.time()-t0:.0f}s)")
        if bad >= a.patience:
            log(f"[{a.name}] early stop"); write_json(run / "status.json", dict(state="early_stopped", epoch=ep + 1, best_eer=best)); break
    else:
        write_json(run / "status.json", dict(state="finished", epoch=a.epochs, best_eer=best))
    f_steps.close(); f_ep.close(); tb.close()
    del tr_dl, dv_dl
    if not a.no_eval:
        model.load_state_dict(torch.load(run / "best.pt", map_location=dev_))
        full_eval(model, a.name, dev_, smoke=a.smoke, workers=a.workers)
    cfg2 = read_json(run / "run.json", {}); cfg2["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); cfg2["best_dev_eer"] = best
    write_json(run / "run.json", cfg2)


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc(); sys.exit(3)
    except Exception:
        traceback.print_exc(); sys.exit(1)
