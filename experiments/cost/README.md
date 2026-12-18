```bash
uv run python -m experiments.runner.launch --experiment cost --gpus 0 --per-gpu 1
uv run python -m experiments.cost.sample_timing
uv run python -m experiments.cost.make_table
```