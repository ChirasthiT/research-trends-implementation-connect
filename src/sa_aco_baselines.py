"""
[ADAPTED] Simulated Annealing (SA) and Ant Colony Optimization (ACO) from the official
MPM-LLM4DSE repository (official/dse.py: SAExplorer and ACOExplorer), run on DB4HLS.

Both are fully OFFLINE (no LLM calls) and receive a BudgetedSpace (evaluator.py), so each
can read the QoR of at most `budget` different designs. They are *adaptations* of the
official algorithms, not exact copies; every deviation is tagged below and listed in CHANGES.md.

--------------------------------------------------------------------------------------------
Scalar fitness ("quality") -- why it needs an adaptation
--------------------------------------------------------------------------------------------
The official SA / ACO rank designs by ONE number, `result.quality`, computed from the MPM
predictor's outputs (dse.py: perf_as_quality / eff_as_quality). `FLAGS.norm_method` and the
predictor's normalisation statistics live in files that are not part of the repository we have
(src/config.py), so the exact quality values cannot be recovered. DB4HLS gives raw latency
(cycles) and raw LUT counts, so we mimic the SHAPE of the official eff_as_quality:

    official:  quality = log10( 1 / (perf * area) + 1 ),   area = sum of 0.25 * utilization
    here:      quality = log10( 1 / (perf * area) + 1 ),
               perf = latency / reference_latency,
               area = LUT / LUT_CAPACITY_OF_THE_FPGA            (xczu9eg: 274080 LUTs)

  * LUT_CAPACITY is a fixed, known constant of the target FPGA (db4hls.DEVICE), exactly the
    kind of "utilization" the official code uses.
  * reference_latency is the latency of the FIRST valid design the run evaluates. It is a
    value the run has already paid for, so no normalisation statistic is ever computed from
    designs that were not evaluated. It only rescales quality; the ORDER of designs does not
    depend on it.
  * HIGHER quality = BETTER (smaller latency x area). An infeasible design gets quality 0,
    which is worse than every feasible design (their quality is > 0).
  * SA accepts a move when `delta = current_quality - new_quality < 0` or with probability
    exp(-delta / T); ACO adds the quality as pheromone. Both treat "bigger = better".
  * Only SA / ACO use this scalar. The ADRS score and the Pareto fronts in the reports always
    use the real two objectives (latency, LUT).
"""

import math
import random as _random

import numpy as np

import db4hls
from evaluator import BudgetExhausted
from llm4dse import result_number_for

# ---------------------------------------------------------------------------------------------
# Parameters. ACO values are the official ones (alpha 1, beta 2, rho 0.1).
# SA: the official code reads them from FLAGS (src/config.py), which we do not have, so the
# values below are OUR documented defaults. They are part of every experiment's identity.
# ---------------------------------------------------------------------------------------------
SA_PARAMS = {"initial_temperature": 1.0, "stop_temperature": 0.01, "cooling_rate": 0.05,
             "neighbor_distance_rate": 0.25, "num_top_designs": 10}
ACO_PARAMS = {"alpha": 1.0, "beta": 2.0, "rho": 0.1}          # official ACOExplorer values
ACO_MAX_STALLED_ITERATIONS = 100   # [NEW] stop if 100 colonies in a row found no new design


class ScalarFitness:
    """[ADAPTED] quality of one design as a single number, higher = better (see module doc)."""

    def __init__(self):
        self.reference_latency = None

    def quality(self, result):
        if not result["valid"]:
            return 0.0
        if self.reference_latency is None:        # first feasible design seen by this run
            self.reference_latency = float(result["latency"])
        perf = result["latency"] / self.reference_latency
        area = result["LUT"] / db4hls.DEVICE["lut"]
        return math.log10(1.0 / (perf * area) + 1.0)


# =============================================================================================
# Simulated Annealing   [ADAPTED from official dse.py: SAExplorer.run]
# =============================================================================================
def sa(space, budget=100, seed=0, params=None):
    """Simulated annealing as in SAExplorer.run, with DB4HLS lookups.

    One round of the official algorithm:
      1. evaluate the candidate list and keep the 10 best valid designs seen so far
      2. for each of `result_number` repetitions, and for each of those 10 designs, create a
         NEIGHBOUR by moving every pragma by a random number of steps inside its value list
         (at most ceil(len(values) * neighbor_distance_rate) steps, clipped to the domain)
      3. evaluate the neighbour; accept it with the Metropolis rule
             delta = quality(current) - quality(neighbour)       (>0 means the neighbour is worse)
             accept if delta < 0   or   random() < exp(-delta / T)
         Accepted neighbours become the candidate list of the next round
      4. cool down:  T = T / (1 + cooling_rate)
    The loop ends when T < stop_temperature or the budget is used up.

    Budget: step 3 is a real lookup, so EVERY neighbour that is looked up for the first time
    is charged, also the ones that SA then rejects. Designs seen before are free.
    """
    p = {**SA_PARAMS, **(params or {})}
    rng = _random.Random(seed)
    options = space.pragmas_possible_value
    fitness = ScalarFitness()
    pop_size = result_number_for(space.space_size)              # official: self.result_number
    max_step = {k: math.ceil(len(v) * p["neighbor_distance_rate"]) for k, v in options.items()}

    def random_solution():
        return {k: rng.choice(v) for k, v in options.items()}

    # [FIX] the official code appends the SAME dict `result_number` times (one shared object);
    # here the initial candidates are `result_number` independent random designs.
    candidates = [random_solution() for _ in range(pop_size)]
    top = {}                       # row -> quality of the best valid designs (official best_results_dict)
    temperature = p["initial_temperature"]
    stats = {"temperature_steps": 0, "neighbours_evaluated": 0, "accepted": 0, "restarts": 0}

    try:
        while temperature >= p["stop_temperature"]:
            # 1) evaluate the candidates, keep the best `num_top_designs` valid ones
            for cfg in candidates:
                row = space.row_of(cfg)[0]
                result = space.evaluate(row)
                if result["valid"]:
                    top[row] = fitness.quality(result)
                    if len(top) > p["num_top_designs"]:
                        worst = min(top, key=top.get)
                        del top[worst]
            if not top:
                # [NEW] nothing feasible yet: draw fresh random candidates instead of looping on empty
                candidates = [random_solution() for _ in range(pop_size)]
                stats["restarts"] += 1
                temperature /= 1 + p["cooling_rate"]
                continue

            # 2) + 3) neighbours of the current best designs, Metropolis acceptance
            best = sorted(top.items(), key=lambda kv: -kv[1])
            next_candidates = []
            for _ in range(pop_size):
                for row, current_quality in best:
                    solution = space.config_of(row)
                    neighbour = {}
                    for name, value in solution.items():
                        values = options[name]
                        index = values.index(value) + rng.randint(-max_step[name], max_step[name])
                        neighbour[name] = values[index] if 0 <= index < len(values) else value
                    new_row = space.row_of(neighbour)[0]
                    new_quality = fitness.quality(space.evaluate(new_row))   # may raise BudgetExhausted
                    stats["neighbours_evaluated"] += 1
                    delta = current_quality - new_quality
                    if delta < 0 or rng.random() < math.exp(-delta / temperature):
                        next_candidates.append(neighbour)
                        stats["accepted"] += 1
            candidates = next_candidates
            # 4) cooling
            temperature /= 1 + p["cooling_rate"]
            stats["temperature_steps"] += 1
    except BudgetExhausted:
        pass
    return list(space.order), stats


# =============================================================================================
# Ant Colony Optimization   [ADAPTED from official dse.py: ACOExplorer]
# =============================================================================================
class Ant:
    """One ant = one complete configuration (one allowed value for every pragma)."""

    def __init__(self):
        self.solution = {}
        self.fitness = 0.0        # scalar quality, higher = better
        self.violation = 0        # 1 = infeasible synthesis result (official attribute, always 0 there)


def _heuristic(values):
    """Heuristic information eta for each allowed value of one pragma (bigger = more attractive).

    [OFFICIAL] numeric values: eta = 1 / (value + 1e-6)   (prefers small factors = small area)
               text values:    eta = 1 / (position + 1)   (prefers the first listed value)
    [ADAPTED]  the official formula assumes positive numbers. DB4HLS encodes 'complete
               partitioning' as factor 0, and 1 / (0 + 1e-6) = 1e6 would make that single value
               swallow all probability. Domains that contain 0, negative numbers or a mix of
               text and numbers therefore use the position-based rule too.
    """
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in values):
        return np.array([1.0 / (v + 1e-6) for v in values])
    return np.array([1.0 / (i + 1) for i in range(len(values))])


def aco(space, budget=100, seed=0, params=None):
    """Ant colony optimization as in ACOExplorer, with DB4HLS lookups.

    Each iteration `result_number` ants each build a full configuration by choosing, for every
    pragma independently, a value with probability

            P(value) ~ pheromone[value]^alpha * heuristic[value]^beta      (then normalised)

    Every new configuration is looked up (budget charged once); its scalar quality is the ant's
    fitness. Feasible ants that no other ant in the archive beats join the archive. Finally
    pheromone evaporates (tau *= 1 - rho) and every archived ant deposits `fitness` pheromone on
    the values it used, so good values become more likely next time.

    Termination: the budget, or `ACO_MAX_STALLED_ITERATIONS` iterations that found no new design
    (the colony has converged on already-evaluated designs). Stopping early is reported in the
    run's `evaluations` column; the curve is NOT padded with invented evaluations.
    """
    p = {**ACO_PARAMS, **(params or {})}
    rng = _random.Random(seed)
    options = space.pragmas_possible_value
    names = list(options)
    fitness = ScalarFitness()
    n_ants = result_number_for(space.space_size)               # official: self.result_number
    pheromone = {k: np.ones(len(v)) for k, v in options.items()}   # official initialisation
    heuristic = {k: _heuristic(v) for k, v in options.items()}
    archive = []                                                # official self.pareto_front
    stats = {"iterations": 0, "stalled_stop": 0}
    stalled = 0

    def probabilities(name):
        weights = (pheromone[name] ** p["alpha"]) * (heuristic[name] ** p["beta"])
        total = weights.sum()
        if not np.isfinite(total) or total <= 0:               # safety net: never an invalid distribution
            return np.full(len(weights), 1.0 / len(weights))
        return weights / total

    try:
        while True:
            evaluated_before = space.n_evaluated
            ants = []
            for _ in range(n_ants):
                ant = Ant()
                if space.n_evaluated == 0 and not ants:
                    ant.solution = {k: options[k][0] for k in names}   # official: first ant = first values
                else:
                    for k in names:
                        idx = rng.choices(range(len(options[k])), weights=probabilities(k))[0]
                        ant.solution[k] = options[k][idx]
                result = space.evaluate(space.row_of(ant.solution)[0])  # may raise BudgetExhausted
                ant.fitness = fitness.quality(result)
                ant.violation = 0 if result["valid"] else 1
                ants.append(ant)

            # official update_pareto_front: keep ants that no archived ant beats (scalar compare)
            for ant in ants:
                if ant.violation > 0:
                    continue
                keep = True
                for member in archive[:]:
                    if ant.fitness > member.fitness:
                        archive.remove(member)
                    elif member.fitness > ant.fitness:
                        keep = False
                        break
                if keep:
                    archive.append(ant)

            # official update_pheromone: evaporate, then reinforce with the archive
            for k in names:
                pheromone[k] *= 1 - p["rho"]
            for member in archive:
                for k in names:
                    pheromone[k][options[k].index(member.solution[k])] += member.fitness

            stats["iterations"] += 1
            stalled = stalled + 1 if space.n_evaluated == evaluated_before else 0
            if stalled >= ACO_MAX_STALLED_ITERATIONS:
                stats["stalled_stop"] = 1
                break
    except BudgetExhausted:
        pass
    return list(space.order), stats
