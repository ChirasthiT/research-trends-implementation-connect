"""Phase 2 design-space-exploration harness on DB4HLS.

Modules
-------
data         load and encode a DB4HLS configuration space (all points, incl. failed syntheses)
oracle       lookup-based "HLS run" with evaluation accounting
metrics      exact Pareto front, ADRS, hypervolume
ted          transductive experimental design (Liu & Carloni, DAC'13, Algs. 2-3)
liu_carloni  iterative-refinement DSE with RF / GPR surrogates (Liu & Carloni, DAC'13)
sun_dcgp     correlated multi-objective (deep-kernel) GP + EIPV BO (Sun et al., TODAES'22)
baselines    random search (the Phase 1 sampling regime)
runner       experiment grid + trace storage
"""
