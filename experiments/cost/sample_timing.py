"""Sampling time and inversion error of the saved cost models, at each model's default steps.

SSTM inverts with its pullback default (50 bisection steps), GNF with the authors' own
inversion (20 steps on [-20, 20]). Z is the one saved with the model by the cost run.
Per model: one untimed check inversion at the run's settings (must reproduce the saved X,
also the warm-up), then `--repeats` timed inversions; the median is reported. Read-only on
the models; writes one JSON next to them and refuses to overwrite it.

    uv run python -m experiments.cost.sample_timing [--repeats 5]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.synthetic import experiment as syn
from experiments.cost.timing import Phase


def load(path, cfg):
    """Rebuild a saved model, restoring the fit-time state that state_dict does not hold."""
    model_name, d, n, seed = re.match(r".*/funnel_(\w+?)_d(\d+)_n(\d+)_seed(\d+)\.pt", str(path)).groups()
    d, n, seed = int(d), int(n), int(seed)
    s = torch.load(path, weights_only=False, map_location="cpu")
    if model_name == "gnf":
        m = syn.build_model("gnf", d, seed, None, None, None, gnf=cfg["GNF"], n=n)
        m.d_, m.flow = d, m._build(d).to(m.device)
        m.flow.load_state_dict(s["state_dict"])
        for c in m.flow.getConditioners():          # committed DAG: the flags post_process sets
            if float(c.dag_const) == 0.0:
                c.stoch_gate, c.noise_gate, c.s_thresh, c.h_thresh = False, False, False, 0.
    else:
        m = syn.build_model(model_name, d, seed, None, None, None, cfg["SSTM"])
        m.load_state_dict(s["state_dict"])
        m.K, m.is_fitted_ = d, True
        m.ordering.use_sparsity = True              # fit turns it on after warmup; not in state_dict
        X_train = syn.prepare_data(cfg, "funnel", None, d, None, n, seed)[2]   # same draw + scaler as the run
        m.x_min_ = torch.tensor(X_train.min(axis=0), dtype=torch.float32, device=m.device)
        m.x_max_ = torch.tensor(X_train.max(axis=0), dtype=torch.float32, device=m.device)
        m.eval()
    return model_name, d, n, seed, m, s["Z"], s["X"]    


def main():
    if not torch.cuda.is_available():
        raise SystemExit("sample_timing needs CUDA: CPU/MPS timings are not comparable")
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    cfg = yaml.safe_load(open("experiments/config.yaml"))["cost"]
    models_dir = Path(cfg["save_models"])
    out_path = models_dir.parent / "sampling_default_steps.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; not overwriting")
    rows = []
    paths = sorted(models_dir.glob("funnel_*.pt"))
    if not paths:
        raise SystemExit(f"no saved models in {models_dir}; run the cost experiment first")
    for path in paths:
        model_name, d, n, seed, m, Z, X_saved = load(path, cfg)
        is_map = model_name != "gnf"
        run_kw = ({"n_bisect": int(cfg["sample_n_bisect"])}
                  if is_map and cfg.get("sample_n_bisect") else {})   # the cost run's own setting
        X_check = m.pullback(Z, **run_kw)            # check vs the saved X; doubles as warm-up
        timings, mems = [], []
        for _ in range(a.repeats):
            ph = Phase()
            X = m.pullback(Z)                        # default: SSTM 50 steps, GNF their inversion
            t = ph.done("sample")
            timings.append(t["sample_seconds"]); mems.append(t["peak_mem_sample_mb"])
        ok = np.isfinite(X).all(axis=1)
        err = np.abs(m.pushforward(X[ok]) - Z[ok])
        rows.append(dict(model=model_name, d=d, n=n, seed=seed, n_bisect=50 if is_map else 20, n_s=len(Z),
                         check_maxdiff_vs_saved_X=float(np.nanmax(np.abs(X_check - X_saved))),
                         sample_seconds_median=float(np.median(timings)), sample_seconds=timings,
                         peak_mem_sample_mb=max(mems),
                         finite_frac=float(ok.mean()), err_mean=float(err.mean()),
                         err_median=float(np.median(err)), err_max=float(err.max()),
                         rows_err_gt_1e2=int((err > 1e-2).any(axis=1).sum()),
                         device=torch.cuda.get_device_name()))
        print(json.dumps(rows[-1]))
    out_path.write_text(json.dumps(rows, indent=1))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()