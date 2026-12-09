"""B0 baselines: LFCC utterance statistics + logistic regression, and LFCC frames + 2x diagonal GMM (bona vs spoof).
python -m pipeline.train_classic --name b0_lr --kind lr [--smoke]"""
import argparse, sys, time, traceback
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from pipeline.common import *
from pipeline.data import *
from pipeline.models import build_model, n_params
from pipeline.evaluate import eer_thr, full_eval, score_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--kind", choices=["lr", "gmm"], required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); setup_env()
    np.random.seed(a.seed); torch.manual_seed(a.seed)
    run = RUNS / a.name; run.mkdir(parents=True, exist_ok=True)
    dev_ = torch.device("cuda")
    tr, dv = load_manifest("la_train"), load_manifest("la_dev")
    if a.smoke:
        tr, dv = tr.sample(200, random_state=0), dv.sample(150, random_state=0)
    model = build_model("b0_lr" if a.kind == "lr" else "b0_gmm").to(dev_).eval()
    write_json(run / "run.json", dict(vars(a), params_note="fitted with sklearn, params of final model counted", started=time.strftime("%Y-%m-%d %H:%M:%S")))
    dl = make_loader(ClipDataset(tr, "random", False, None, seed=a.seed), 64, False, a.workers, persistent=False)
    t0 = time.time(); feats, ys, frames = [], [], {0: [], 1: []}
    rs = np.random.RandomState(a.seed)
    with torch.no_grad():
        for x, y, _ in dl:
            x = x.to(dev_)
            if a.kind == "lr":
                feats.append(model.front.stats(x).cpu().numpy())
            else:
                f = model.front.frames(x).transpose(1, 2).cpu().numpy()  # (B,N,40)
                for b in range(len(y)):
                    k = int(y[b]); sel = rs.choice(f.shape[1], 40, replace=False); frames[k].append(f[b, sel])
            ys.append(y.numpy())
    ys = np.concatenate(ys)
    if a.kind == "lr":
        X = np.concatenate(feats); mu, sd = X.mean(0), X.std(0) + 1e-6
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((X - mu) / sd, ys)
        model.mu.copy_(torch.tensor(mu)); model.sd.copy_(torch.tensor(sd))
        model.lin.weight.data = torch.tensor(clf.coef_, dtype=torch.float32, device=dev_); model.lin.bias.data = torch.tensor(clf.intercept_, dtype=torch.float32, device=dev_)
    else:
        F0, F1 = np.concatenate(frames[0]), np.concatenate(frames[1])
        allf = np.concatenate([F0, F1]); gm, gs = allf.mean(0), allf.std(0) + 1e-6
        model.gm.copy_(torch.tensor(gm)); model.gs.copy_(torch.tensor(gs))
        for n, F_ in (("b", F0), ("s", F1)):
            k = min(64, max(2, len(F_) // 50))
            g = GaussianMixture(k, covariance_type="diag", max_iter=40, reg_covar=1e-3, random_state=a.seed).fit((F_ - gm) / gs)
            if k == 64:
                getattr(model, f"w_{n}").copy_(torch.tensor(g.weights_, dtype=torch.float32)); getattr(model, f"mu_{n}").copy_(torch.tensor(g.means_, dtype=torch.float32))
                getattr(model, f"var_{n}").copy_(torch.tensor(g.covariances_, dtype=torch.float32))
            else:
                log("smoke: too few frames, GMM left at init")
    log(f"[{a.name}] fitted in {time.time()-t0:.0f}s, params={n_params(model)}")
    r = score_df(model, dv, dev_, workers=a.workers)
    eer, thr = eer_thr(dv.label.values, r["score"])
    log(f"[{a.name}] dev EER {eer*100:.2f}%")
    torch.save(model.state_dict(), run / "best.pt")
    pd.DataFrame([dict(epoch=1, dev_eer=eer, dev_thr=thr, sec=time.time() - t0)]).to_csv(run / "epochs.csv", index=False)
    write_json(run / "status.json", dict(state="finished", epoch=1, best_eer=eer))
    full_eval(model, a.name, dev_, smoke=a.smoke, workers=a.workers)
    c = read_json(run / "run.json"); c["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); c["best_dev_eer"] = eer; write_json(run / "run.json", c)


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc(); sys.exit(3)
    except Exception:
        traceback.print_exc(); sys.exit(1)
