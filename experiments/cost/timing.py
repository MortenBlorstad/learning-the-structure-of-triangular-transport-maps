
import torch
import time
import numpy as np
from pathlib import Path
from triangularmap.sstm import SSTM
def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


class Phase:
    """Wall-clock + peak CUDA memory of one phase (fit / eval). Read-only bookkeeping:
    synchronize and the peak-memory reset touch no RNG and no numerics."""
    def __init__(self):
        _sync()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()

    def done(self, tag: str, model=None) -> dict:
        _sync()
        mem = (round(torch.cuda.max_memory_allocated() / 2**20, 1)
               if torch.cuda.is_available() else None)
        out = {f"{tag}_seconds": round(time.perf_counter() - self.t0, 3),
               f"peak_mem_{tag}_mb": mem}
        # fit's TrainMemory resets the peak counter per epoch: fold its overall peak back in, and
        # report the training-steps-only peak next to it (SSTM and GNF fits only)
        if model is not None and getattr(model, "peak_mem_train_mb_", None) is not None:
            out[f"peak_mem_{tag}_mb"] = max(mem, model.peak_mem_fit_all_mb_)
            out["peak_mem_train_mb"] = model.peak_mem_train_mb_
        return out


def sample_timed(model, cfg, base) -> dict:
    """Optional, after every reported metric: time drawing cfg["time_sampling"] samples
    (x = T^{-1}(z)) and record the round-trip error |T(x) - z|; cfg["sample_n_bisect"] sets the
    SSTM bisection steps (pullback default 50). cfg["save_models"] saves the weights and
    the raw draws. z comes from its own seeded generator, never the global RNG."""
    n_s, save_dir = int(cfg.get("time_sampling") or 0), cfg.get("save_models")
    if not hasattr(model, "pullback") or not (n_s or save_dir):
        return {}
    out, Z, X = {}, None, None
    if n_s:
        Z = np.random.default_rng([int(base["seed"]), 2026]).standard_normal((n_s, base["d"])).astype(np.float32)
        kw = {"n_bisect": int(cfg["sample_n_bisect"])} if cfg.get("sample_n_bisect") and isinstance(model, SSTM) else {}
        ph = Phase()
        X = model.pullback(Z, **kw)
        out.update(ph.done("sample"))
        ok = np.isfinite(X).all(axis=1)
        err = np.abs(model.pushforward(X[ok]) - Z[ok]) if ok.any() else np.full((1, 1), np.nan)
        out.update({"sample_n": n_s, "sample_n_bisect": kw.get("n_bisect", 50 if isinstance(model, SSTM) else 20),
                    "sample_finite_frac": float(ok.mean()),
                    "sample_roundtrip_med": float(np.median(err)), "sample_roundtrip_max": float(err.max())})
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        net = getattr(model, "flow", model)
        torch.save({"state_dict": net.state_dict(), "Z": Z, "X": X},
                   Path(save_dir) / f"{base['sampler']}_{base['model']}_d{base['d']}_n{base['n']}_seed{base['seed']}.pt")
    return out