"""Re-evaluate every finished run (best.pt) on the full, final test registry (LA, ITW, Codecfake, robustness...).
Idempotent; skips runs whose metrics.json already contains every currently-available test.  python -m pipeline.eval_all"""
import sys, traceback
import torch
from pipeline.common import *
from pipeline.models import build_model
from pipeline.evaluate import full_eval, test_registry


def main():
    setup_env(); dev = torch.device("cuda")
    for rd in sorted(RUNS.glob("*/best.pt")):
        name = rd.parent.name
        if name.startswith("smoke"): continue
        cfg = read_json(rd.parent / "run.json", {})
        have = read_json(RESULTS / "runs" / name / "metrics.json", {}).get("tests", {})
        if all(t in have for t in test_registry()):
            log(f"{name}: all tests present"); continue
        try:
            if "kind" in cfg: m = build_model("b0_lr" if cfg["kind"] == "lr" else "b0_gmm")
            else: m = build_model(cfg["model"], cfg.get("branches", "ABC"))
            m.load_state_dict(torch.load(rd, map_location="cpu")); m.to(dev)
            full_eval(m, name, dev)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
