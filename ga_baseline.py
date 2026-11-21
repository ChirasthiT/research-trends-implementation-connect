"""
Baselines WITHOUT the LLM, run on the same DB4HLS kernel with the same budget.

ga()      [OFFICIAL dse.py: EAExplorer.run] the genetic algorithm MPM-LLM4DSE ships as its
          non-LLM explorer: random population of result_number designs, tournament of 3,
          uniform crossover (p_cs = 0.1), random mutation (p_mt = 0.1).
random()  [NEW] plain random sampling, the usual DSE reference point.
"""

import random as _random

from llm4dse import pareto_ranks, result_number_for


def ga(ds, budget=100, seed=0, max_generations=500):
    rng = _random.Random(seed)
    options = ds.pragmas_possible_value                     # config_options (official)
    pop_size = result_number_for(len(ds.table))             # official: self.result_number
    p_cs, p_mt = 0.1, 0.1                                    # official values

    # official: random initial population, one random value per pragma
    population = [{k: rng.choice(v) for k, v in options.items()} for _ in range(pop_size)]
    order = []
    for _ in range(max_generations):
        if len(order) >= budget:
            break
        rows = [ds.row_of(cfg)[0] for cfg in population]
        for r in rows:                                       # official: get_results(population)
            if r not in order and len(order) < budget:      # [CHANGED] a design costs one
                order.append(r)                              # evaluation only the first time
        results = [ds.evaluate(r) for r in rows]

        # [CHANGED] official fitness_1 = one 'quality' number per design; here each design's
        # Pareto rank within the population (lower = better, invalid = worst)
        pts = [(x["latency"], x["LUT"]) if x["valid"] else (float("inf"), float("inf"))
               for x in results]
        rank = pareto_ranks(pts)

        # official: tournament selection with 3 contestants
        selected = []
        for _ in range(pop_size):
            contestants = rng.sample(range(pop_size), k=3)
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
    return order, {}


def random_search(ds, budget=100, seed=0):
    rng = _random.Random(seed)
    return rng.sample(range(len(ds.table)), budget), {}
