"""Rebuild results/SUMMARY.md, figures, bundle.zip and (best effort) push to branch `results`.
Safe to run any time on partial results.  python -m pipeline.report [--final] [--no_push]"""
import glob, os, re, shutil, subprocess, sys, zipfile, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pipeline.common import *

FIG = RESULTS / "figures"
TESTS_MAIN = ["la_eval", "itw", "codecfake_C1", "codecfake_C2", "codecfake_C3"]
ROB = ["robust_clean", "robust_snr20", "robust_snr10", "robust_snr5", "robust_mp3_64k", "robust_opus_16k", "robust_tel8k"]


def group(name):
    return re.sub(r"_s\d+$", "", name)


def load_all():
    out = {}
    for p in sorted((RESULTS / "runs").glob("*/metrics.json")):
        out[p.parent.name] = read_json(p)
    return out


def ms(vals, pct=True):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v: return "n/a"
    k = 100 if pct else 1
    s = f"{np.mean(v)*k:.2f}" if len(v) == 1 else f"{np.mean(v)*k:.2f} ± {np.std(v)*k:.2f}"
    return s + (f" (n={len(v)})" if len(v) > 1 else "")


def table(rows, header):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for r in rows: s += "| " + " | ".join(str(c) for c in r) + " |\n"
    return s


def metric_table(res, tests, key="eer", pct=True):
    groups = {}
    for n, r in res.items(): groups.setdefault(group(n), []).append(r)
    rows = []
    for g, rs in groups.items():
        rows.append([g] + [ms([r["tests"].get(t, {}).get(key) for r in rs], pct) for t in tests])
    return table(rows, ["model"] + tests)


def make_figures(res):
    FIG.mkdir(parents=True, exist_ok=True)
    # training curves
    runs = sorted(p.parent.name for p in RUNS.glob("*/epochs.csv"))
    if runs:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for n in runs:
            d = pd.read_csv(RUNS / n / "epochs.csv")
            if "dev_eer" in d and len(d) > 1:
                ax[0].plot(d.epoch, d.dev_eer * 100, label=n)
                if "train_loss" in d: ax[1].plot(d.epoch, d.train_loss, label=n)
        ax[0].set_title("dev EER (%)"); ax[1].set_title("train loss"); ax[0].set_xlabel("epoch"); ax[1].set_xlabel("epoch")
        ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(FIG / "training_curves.png", dpi=120); plt.close(fig)
    if not res: return
    groups = {}
    for n, r in res.items(): groups.setdefault(group(n), []).append(r)
    # model comparison on tests
    tests = [t for t in TESTS_MAIN + ["la_eval_sub_trim"] if any(t in r["tests"] for rs in groups.values() for r in rs)]
    if tests:
        fig, ax = plt.subplots(figsize=(10, 4.5)); w = 0.8 / len(groups)
        for i, (g, rs) in enumerate(groups.items()):
            m = [np.mean([r["tests"][t]["eer"] * 100 for r in rs if t in r["tests"] and "eer" in r["tests"][t]] or [np.nan]) for t in tests]
            ax.bar(np.arange(len(tests)) + i * w, m, w, label=g)
        ax.set_xticks(np.arange(len(tests)) + 0.4 - w / 2); ax.set_xticklabels(tests, rotation=20); ax.set_ylabel("EER (%)"); ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(FIG / "model_comparison_tests.png", dpi=120); plt.close(fig)
    # robustness
    rob = [t for t in ROB if any(t in r["tests"] for rs in groups.values() for r in rs)]
    if rob:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for g, rs in groups.items():
            ax.plot(range(len(rob)), [np.mean([r["tests"][t]["eer"] * 100 for r in rs if t in r["tests"] and "eer" in r["tests"][t]] or [np.nan]) for t in rob], marker="o", label=g)
        ax.set_xticks(range(len(rob))); ax.set_xticklabels([t.replace("robust_", "") for t in rob], rotation=20); ax.set_ylabel("EER (%)"); ax.legend(fontsize=6)
        ax.set_title("Robustness to noise / compression (2000 LA eval files)"); fig.tight_layout(); fig.savefig(FIG / "robustness.png", dpi=120); plt.close(fig)
    # branch weights by attack
    for n, r in res.items():
        bw = r["tests"].get("la_eval_sub", {}).get("branch_w_by_attack")
        if bw and n.startswith("tb_s0"):
            atk = sorted(bw); M = np.array([bw[a] for a in atk])
            fig, ax = plt.subplots(figsize=(9, 4)); b = np.zeros(len(atk))
            for j, lab in enumerate(["A raw wave", "B log-mel", "C prosody"]):
                ax.bar(atk, M[:, j], bottom=b, label=lab); b += M[:, j]
            ax.set_ylabel("mean gate weight"); ax.legend(); ax.set_title(f"{n}: branch weights by attack (LA eval subset)")
            fig.tight_layout(); fig.savefig(FIG / f"branch_weights_{n}.png", dpi=120); plt.close(fig)
    # t-SNE across epochs for TriBranch seed 0
    tsne_embeddings()


def tsne_embeddings(name="tb_s0"):
    files = sorted((RUNS / name / "emb").glob("ep_*.npz"))
    if len(files) < 2: return
    out = FIG / f"tsne_{name}.png"
    if out.exists() and out.stat().st_mtime > files[-1].stat().st_mtime: return
    try:
        from sklearn.manifold import TSNE
        pick = sorted(set(np.linspace(0, len(files) - 1, min(6, len(files))).astype(int)))
        fig, axs = plt.subplots(1, len(pick), figsize=(3.2 * len(pick), 3.4))
        axs = np.atleast_1d(axs)
        for ax, k in zip(axs, pick):
            z = np.load(files[k]); e = z["emb"].astype(np.float32)[:1000]
            p = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(e)
            ax.scatter(p[:, 0], p[:, 1], c=z["label"][:1000], s=3, cmap="coolwarm"); ax.set_title(f"epoch {k+1}", fontsize=8); ax.axis("off")
        fig.suptitle(f"{name}: dev embeddings (blue=bona fide, red=spoof)", fontsize=9); fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
    except Exception as e:
        log(f"tsne failed {e!r}")


def summary(res):
    st = read_json(RUNS / "state.json", {})
    L = ["# Results summary", "", f"_Auto-generated {time.strftime('%Y-%m-%d %H:%M')} by `pipeline/report.py`. Partial results are normal while the queue runs._", "",
         "**Protocol.** Positive class = spoof. EER is threshold-free (main metric). F1 / precision / recall / FPR use the threshold chosen at the EER point on ASVspoof2019 LA **dev** only, then applied unchanged to every test. "
         "Input 16 kHz, 4 s (64 000 samples), centre crop at test, random crop in training. In-the-Wild and Codecfake are test-only. Mean ± std over seeds where n>1 (n shown). Nothing was tuned on test data.", ""]
    groups = {}
    for n, r in res.items(): groups.setdefault(group(n), []).append(r)
    rows = []
    for g, rs in groups.items():
        rows.append([g, len(rs), f"{rs[0]['params']:,}", ms([r["dev"]["eer"] for r in rs]), ms([r["tests"].get("la_eval", {}).get("eer") for r in rs]),
                     ms([r["tests"].get("itw", {}).get("eer") for r in rs]), ms([r.get("latency_cpu_ms") for r in rs], False), ms([r.get("latency_gpu_ms") for r in rs], False)])
    L += ["## 1. Main table (EER %, lower is better)", table(rows, ["model", "seeds", "params", "dev EER", "LA eval EER", "In-the-Wild EER", "CPU ms/4s clip", "GPU ms/4s clip"]), ""]
    L += ["## 2. EER (%) on all test sets", metric_table(res, [t for t in TESTS_MAIN if any(t in r["tests"] for r in res.values())]), ""]
    L += ["## 3. PR-AUC", metric_table(res, ["la_eval", "itw"], "pr_auc", False), "", "## 4. F1 at dev threshold", metric_table(res, ["la_eval", "itw"], "f1", False), ""]
    L += ["## 5. Precision / recall / FPR at dev threshold (In-the-Wild)",
          table([[g] + [ms([r["tests"].get("itw", {}).get(k) for r in rs], False) for k in ("precision", "recall", "fpr")] for g, rs in groups.items()], ["model", "precision", "recall", "FPR"]), ""]
    L += ["## 6. Silence-shortcut diagnostic (LA eval subset 10k: normal vs leading/trailing silence trimmed, EER %)",
          metric_table(res, ["la_eval_sub", "la_eval_sub_trim"]),
          "A large rise after trimming means the model partly relies on silence duration (known ASVspoof2019 shortcut).", ""]
    rob = [t for t in ROB if any(t in r["tests"] for r in res.values())]
    if rob: L += ["## 7. Robustness (EER %, 2000 LA eval files, same files under each corruption)", metric_table(res, rob), ""]
    L += ["## 8. Run status and cost", table([[n, s.get("status"), f"{s.get('seconds', 0)/60:.0f} min", s.get("reason", "") or (("rc=%s" % s.get("rc")) if s.get("rc") else "")] for n, s in st.items()], ["job", "status", "time", "note"]), ""]
    fails = [(n, s) for n, s in st.items() if s.get("status") == "failed"]
    if fails:
        L += ["### Failures (traceback tail)"] + [f"**{n}**\n```\n{s.get('traceback','')[-1200:]}\n```" for n, s in fails]
    L += ["", f"Project folder size: {dir_gb(ROOT):.1f} GB (budget {SSD_BUDGET_GB}), runs/: {dir_gb(RUNS):.1f} GB, free disk: {free_gb():.0f} GB."]
    (RESULTS / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    # compact CSV of everything
    rows = []
    for n, r in res.items():
        for t, m in r["tests"].items():
            if "eer" in m: rows.append(dict(run=n, group=group(n), test=t, params=r["params"], **{k: m[k] for k in ("n", "eer", "pr_auc", "roc_auc", "f1", "precision", "recall", "fpr", "threshold")}))
    if rows: pd.DataFrame(rows).to_csv(RESULTS / "all_metrics.csv", index=False)


def bundle():
    z = RESULTS / "bundle.zip"; limit = 190e6; total = 0
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        def add(p, arc):
            nonlocal total
            p = Path(p)
            if p.is_file() and total + p.stat().st_size < limit:
                zf.write(p, arc); total += p.stat().st_size
        for p in [RESULTS / "SUMMARY.md", RESULTS / "all_metrics.csv", RESULTS / "probe_set.csv"]: add(p, p.name)
        for p in FIG.glob("*.png"): add(p, f"figures/{p.name}")
        for d in sorted(RUNS.glob("*/")):
            for f in ("run.json", "epochs.csv", "steps.csv", "status.json"): add(d / f, f"runs/{d.name}/{f}")
        for p in (RESULTS / "runs").glob("*/metrics.json"): add(p, f"metrics/{p.parent.name}.json")
        for sub in ("probe", "emb"):  # TriBranch seed 0 growth logs
            for p in sorted((RUNS / "tb_s0" / sub).glob("*.npz")): add(p, f"runs/tb_s0/{sub}/{p.name}")


def push():
    wt = RESULTS / "_wt"
    try:
        ident = ["-c", "user.name=norawly", "-c", "user.email=norawly@users.noreply.github.com"]
        def g(*a, cwd=ROOT): return subprocess.run(["git", *ident, *a], cwd=cwd, capture_output=True, text=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        if not wt.exists():
            if g("fetch", "origin", "results").returncode == 0:
                g("worktree", "add", "-f", str(wt), "origin/results"); g("checkout", "-B", "results", cwd=wt)
            else:
                g("worktree", "add", "-f", "-B", "results", str(wt), "HEAD"); g("rm", "-rf", ".", cwd=wt)
        # the results branch holds only results/: drop code files inherited from the first commit
        for item in [p.name for p in wt.iterdir() if p.name not in (".git", "results")]:
            g("rm", "-rf", "-q", "--ignore-unmatch", item, cwd=wt); shutil.rmtree(wt / item, ignore_errors=True) if (wt / item).is_dir() else None
        keep = [RESULTS / "SUMMARY.md", RESULTS / "all_metrics.csv", RESULTS / "probe_set.csv"]
        dst = wt / "results"; dst.mkdir(exist_ok=True)
        for p in keep:
            if p.exists(): shutil.copy2(p, dst / p.name)
        shutil.rmtree(dst / "figures", ignore_errors=True); shutil.copytree(FIG, dst / "figures")
        shutil.rmtree(dst / "metrics", ignore_errors=True); (dst / "metrics").mkdir()
        for p in (RESULTS / "runs").glob("*/metrics.json"): shutil.copy2(p, dst / "metrics" / f"{p.parent.name}.json")
        for d in RUNS.glob("*/epochs.csv"):
            (dst / "curves").mkdir(exist_ok=True); shutil.copy2(d, dst / "curves" / f"{d.parent.name}_epochs.csv")
        big = [f for f in dst.rglob("*") if f.is_file() and f.stat().st_size > 50e6]
        for f in big: f.unlink()
        g("add", "-A", cwd=wt)
        if g("diff", "--cached", "--quiet", cwd=wt).returncode != 0:
            g("commit", "-m", "results: auto update\n\nCo-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>", cwd=wt)
            r = g("push", "origin", "results", cwd=wt)
            log(f"push results: rc={r.returncode} {r.stderr[-200:]}")
    except Exception as e:
        log(f"push failed: {e!r}")


if __name__ == "__main__":
    setup_env()
    res = load_all(); RESULTS.mkdir(exist_ok=True)
    summary(res); make_figures(res); bundle()
    if "--no_push" not in sys.argv: push()
    log("report updated")
