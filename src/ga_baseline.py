"""
Baselines WITHOUT the LLM, run on the same DB4HLS kernel with the same budget.

ga()      [ADAPTED from official dse.py: EAExplorer.run] a genetic algorithm. It is NOT standard
          NSGA-II (no crowding distance, no elitist merge of parents + children). It keeps the
          EAExplorer structure: random population of result_number designs, tournament of 3,
          uniform crossover (p_cs = 0.1), random mutation (p_mt = 0.1).
random()  [NEW] plain random sampling, the usual DSE reference point.

Both receive a BudgetedSpace (evaluator.py), so they can never read the QoR of more than
`budget` different designs.

Differences to EAExplorer (see CHANGES.md):
  [FIX]     the old version looked up the QoR of the WHOLE population even when fewer budget
            slots were left. Now designs are evaluated one by one and the run stops the moment
            the budget is used up, so unbudgeted designs are never inspected.
  [FIX]     official tournament picks `fitness.index(max(...))`, which returns the FIRST design
            with that fitness in the whole population, not the winner among the 3 contestants.
            Here the real tournament winner is selected.
  [ADAPTED] official fitness = scalar 'quality' of the MPM predictor (higher = better). Here a
            design's fitness is its Pareto rank inside the population (lower = better, ties
            broken by latency, infeasible designs are worst), which uses both real objectives.
  [ADAPTED] a design already evaluated earlier in the run costs no new budget (official code
            re-evaluates and re-counts it).
"""

import random as _random

from evaluator import BudgetExhausted
from llm4dse import pareto_ranks, result_number_for

GA_PARAMS = {"p_cs": 0.1, "p_mt": 0.1, "tournament_size": 3}   # official values


def ga(space, budget=100, seed=0, max_generations=500):
    rng = _random.Random(seed)
    options = space.pragmas_possible_value                  # config_options (official)
    pop_size = result_number_for(space.space_size)          # official: self.result_number
    p_cs, p_mt = GA_PARAMS["p_cs"], GA_PARAMS["p_mt"]

    # official: random initial population, one random value per pragma
    population = [{k: rng.choice(v) for k, v in options.items()} for _ in range(pop_size)]
    try:
        for _ in range(max_generations):
            # Evaluate the population one design at a time. A repeated design is free; when the
            # budget is used up, BudgetExhausted stops the run before the next design is read.
            results = [space.evaluate(space.row_of(cfg)[0]) for cfg in population]

            # [ADAPTED] fitness = Pareto rank inside this population (lower = better)
            pts = [(x["latency"], x["LUT"]) if x["valid"] else (float("inf"), float("inf"))
                   for x in results]
            rank = pareto_ranks(pts)

            # official: tournament selection with 3 contestants [FIX: real winner]
            selected = []
            for _ in range(pop_size):
                contestants = rng.sample(range(pop_size), k=GA_PARAMS["tournament_size"])
                winner = min(contestants, key=lambda i: (rank[i], pts[i][0]))
                selected.append(population[winner])

            # official: uniform crossover, each pragma swapped with probability p_cs
            offspring = []
            for i in range(0, len(selected) - 1, 2):
                p1, p2 = selected[i], selected[i + 1]
                c1, c2 = {}, {}
                for para in options:
                    if rng.random() < p_cs:
                        c1[para], c2[para] = p2[para], p1[para]
                    else:
                        c1[para], c2[para] = p1[para], p2[para]
                offspring += [c1, c2]

            # official: mutation, each pragma replaced by a random value with probability p_mt
            population = []
            for child in offspring:
                child = dict(child)
                for para in options:
                    if rng.random() < p_mt:
                        child[para] = rng.choice(options[para])
                population.append(child)
            if not population:                   # pop_size < 2: nothing to breed
                break
    except BudgetExhausted:
        pass
    return list(space.order), {}


def random_search(space, budget=100, seed=0):
    """[NEW] Evaluate `budget` different random designs."""
    rng = _random.Random(seed)
    rows = rng.sample(range(space.space_size), min(budget, space.space_size))
    try:
        for row in rows:
            space.evaluate(row)
    except BudgetExhausted:
        pass
    return list(space.order), {}
