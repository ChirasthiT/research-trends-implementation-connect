# Phase 2: sample-efficient surrogate-assisted DSE on DB4HLS

Replicates two Phase 2 papers on the same DB4HLS spaces as Phase 1 (CS 1 `aes_notable`,
CS 365 `backprop_weights3`, CS 331 `stencil2d`), objectives average latency and LUTs:

- Liu & Carloni, DAC 2013: RF/GPR iterative refinement, TED, randomised selection (`liu_carloni.py`, `ted.py`)
- Sun et al., ACM TODAES 2022: correlated multi-objective (deep-kernel) GP + EIPV (`sun_dcgp.py`)

Baselines: random search (Phase 1 sampling) and the Phase 1 Lee & Brooks S+R model used one-shot
(`phase1_baseline.py`, model code copied unchanged from the Phase 1 notebook).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-phase2.txt   # see the torch note inside
mkdir -p data && curl -L -o data/db4hls.sql https://www.db4hls.inf.usi.ch/db4hls.sql
python3 scripts/import_sql_to_sqlite.py             # -> data/db4hls.db (Phase 1 script)
```

## Run

From `src/`:

```bash
# CPU: baselines + Liu & Carloni (10 seeds; budget = max(200, 2% of space))
python -m dse.runner --methods random phase1:S+R lc:basic lc:basic-ST lc:extreme lc:extreme-RT \
    lc:state-of-the-art lc:basic-penalty --seeds 10 --workers 26
# GPU: Sun et al. variants (one runner per GPU)
CUDA_VISIBLE_DEVICES=0 python -m dse.runner --methods sun:dcgp --seeds 10 --workers 3
CUDA_VISIBLE_DEVICES=1 python -m dse.runner --methods sun:cgp --seeds 10 --workers 3
CUDA_VISIBLE_DEVICES=2 python -m dse.runner --methods sun:gp-indep --seeds 10 --workers 3
CUDA_VISIBLE_DEVICES=3 python -m dse.runner --methods sun:dgp-indep sun:dcgp-ted --seeds 5 --workers 3
CUDA_VISIBLE_DEVICES=3 python -m dse.runner --spaces 331 365 --methods sun:dcgp-drop --seeds 5 --workers 3
```

Each run writes `results/phase_2/traces/<space>/<method>/seedNN.npz` (the ordered list of synthesised
configurations); finished runs are skipped, so the grid can be resumed. Then execute
`notebooks/phase_2/db4hls_active_learning_bo.ipynb`, which computes all metrics from the traces.

## Method names

| name | what |
|---|---|
| `random` | random search |
| `phase1:S+R` | Lee & Brooks S+R fit on a random half of the budget, then its predicted fronts synthesised |
| `lc:state-of-the-art`, `lc:basic`, `lc:basic-ST`, `lc:extreme`, `lc:extreme-RT` | Liu & Carloni Table 2 variants |
| `lc:basic-penalty` | `basic` with Sun et al.'s 10x penalty for failed runs |
| `sun:dcgp`, `sun:cgp` | Sun et al. DCGP / CGP |
| `sun:dgp-indep`, `sun:gp-indep` | independent-objective ablations (`gp-indep` = Reagen-style GP-BO) |
| `sun:dcgp-ted`, `sun:dcgp-drop` | TED initial set; failed runs dropped instead of penalised |
