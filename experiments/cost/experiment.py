import torch
from experiments.synthetic import experiment as syn
from experiments.cost.timing import Phase, sample_timed


MODELS = ["learned", "gnf"]
AXES = ("model", "graph", "sem", "d", "e", "n", "seed")


def cells(cfg) -> list:
    return [dict(zip(AXES, t)) for t in syn.build_cells(cfg)]


def cell_id(c) -> str:
    return syn.cell_id(**c)


def logs_cell(c) -> bool:
    return True


def run_one(cell, cfg, *, logger=None, checkpoint_dir=None, n_checkpoints=0) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("cost experiment needs CUDA: CPU/MPS timings and memory are not comparable")
    m, g, d, n, seed = cell["model"], cell["graph"], cell["d"], cell["n"], cell["seed"]
    assert m in MODELS, f"unknown model {m}"
    B, true_order, X_train, X_test, X_val, nt_test, nt_val, sampler = syn.prepare_data(
        cfg, g, cell["sem"], d, cell["e"], n, seed)
    base = {**cell, "sampler": sampler, "nnz_true": int(B.sum())}
    ph = Phase()
    extra = {"n_random_orders": 1}
    if m == "gnf":
        if logger is not None:
            logger.log_every = cfg["log_every_gnf"]
        model = syn.build_model(m, d, seed, B, true_order, X_train, gnf=cfg["GNF"], n=n)
        kw = syn.fit_kw(m, gnf=cfg["GNF"], n=n)
        model.fit(X_train, **kw, X_val=X_val, track_memory=True,
                  eval_every=(logger.log_every if logger else 0))
        syn.history_to_logger(model, logger, dagness=True)
        extra.update({"dagness_final": model.dagness_final_, "gnf_events": model.step_log_[:20]})
    else:                                               # learned (any SSTM variant)
        model = syn.build_model(m, d, seed, B, true_order, X_train, cfg["SSTM"])
        kw = syn.fit_kw(m, be=cfg["SSTM"])
        model.fit(X_train, **kw, logger=logger, X_val=X_val, track_memory=True)
    fit_cost = ph.done("fit", model)
    ph = Phase()
    metrics = syn.eval_both(model, X_train, X_test, X_val, nt_test, nt_val, B, d)
    eval_cost = ph.done("eval")                    
    device = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    return {**base, **fit_cost, **metrics, **eval_cost, **extra, "device": device,
            **sample_timed(model, cfg, base)}