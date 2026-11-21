"""
LLM4DSE: the LLM-driven design space exploration of MPM-LLM4DSE, ported to DB4HLS.

Paper: Xu, Wang & Xiao, "MPM-LLM4DSE: Reaching the Pareto Frontier in HLS with Multimodal
       Learning and LLM-Driven Exploration", DATE 2026.
Code:  https://github.com/wslcccc/MPM-LLM4DSE (commit 10eccad); untouched copies in official/

Each block is labelled:
  [OFFICIAL <file>:<function>]  logic taken from the official repository
  [CHANGED]                     a deliberate, documented change (see README "Differences")
  [NEW]                         glue that the official code does not have

Kept from the paper: prompts (verbatim, mpm_prompts.py), prompt assembly, result_number rule,
<start>{...}<end> parsing, top-10 "high-quality examples", temperature cool-down, the loop.
Omitted: the MPM predictor (ProGraML + ECoGNN + CodeBERT-c). DB4HLS already contains the real
synthesis result of every design, so each design is looked up instead of predicted.
"""

import ast
import random
from math import ceil

from mpm_prompts import HUMAN_NO_FITNESS, HUMAN_WITH_FITNESS, SYSTEM_PROMPTS

NUM_TOP_DESIGNS = 10  # [OFFICIAL dse.py: Explorer.__init__] self.num_top_designs = 10


# ---------------------------------------------------------------------------
# [OFFICIAL prompt.py: llm_process] choose the system prompt and user template by mode
# ---------------------------------------------------------------------------
def llm_process(llm, fitness, current_population, pragmas_possible_value, result_number,
                mode, temperature, seed=0):
    system = SYSTEM_PROMPTS[mode]
    template = HUMAN_NO_FITNESS if mode in ("few-shot", "CoT") else HUMAN_WITH_FITNESS
    # [CHANGED] LangChain's from_template(...).format -> plain str.format (same text)
    user = template.format(current_population=current_population, fitness=fitness,
                           pragmas_possible_value=pragmas_possible_value,
                           result_number=result_number)
    return llm.chat(system, user, temperature, seed=seed)


# ---------------------------------------------------------------------------
# [OFFICIAL prompt.py: PromptExplorer.res_to_config] read <start>{...}<end> lines
# ---------------------------------------------------------------------------
def res_to_config(res):
    res = res.split('\n')
    res = [i for i in res if i.find('<start>') != -1 and i.find('<end>') != -1]
    configs, unreadable = [], 0
    for i in res:
        try:
            text = ('{' + i.split('{')[1]).split('}')[0] + '}'
            configs.append(ast.literal_eval(text))   # [CHANGED] eval() -> safe literal_eval()
        except Exception:
            unreadable += 1                          # [NEW] count instead of crashing
    return configs, unreadable


# ---------------------------------------------------------------------------
# Keeping the top-10 designs ("high-quality examples" in the PEODSE prompt)
# ---------------------------------------------------------------------------
def pareto_ranks(points):
    """Non-dominated sorting: rank 0 = Pareto front, rank 1 = front after removing rank 0..."""
    ranks, left, r = {}, set(range(len(points))), 0
    while left:
        front = {i for i in left if not any(
            points[j][0] <= points[i][0] and points[j][1] <= points[i][1] and points[j] != points[i]
            for j in left)}
        for i in front:
            ranks[i] = r
        left -= front
        r += 1
    return [ranks[i] for i in range(len(points))]


class TopDesigns:
    """[OFFICIAL dse.py: Explorer.update_best] keeps the best NUM_TOP_DESIGNS designs and
    returns True when a new design enters them.
    [CHANGED] The official code ranks by one 'quality' number (max of 1/log2-speedup and
    1/area-score, tuned to its predictor's scaling). Here designs are ranked by Pareto
    dominance on the two real objectives the paper optimizes: latency and LUTs."""

    def __init__(self):
        self.valid = []    # (row, latency, LUT) of every valid evaluated design
        self.best = []     # rows of the current top designs

    def update(self, row, result):
        if not result["valid"]:
            return False
        self.valid.append((row, result["latency"], result["LUT"]))
        ranks = pareto_ranks([(lat, lut) for _, lat, lut in self.valid])
        order = sorted(range(len(self.valid)), key=lambda i: (ranks[i], self.valid[i][1]))
        before = set(self.best)
        self.best = [self.valid[i][0] for i in order[:NUM_TOP_DESIGNS]]
        return row in self.best and row not in before


def result_number_for(ds_size):
    """[OFFICIAL prompt.py: PromptExplorer.run] designs requested per LLM call, by space size."""
    if ds_size <= 500:
        return 10
    if ds_size <= 10000:
        return 20
    if ds_size <= 100000:
        return 30
    return 40


# ---------------------------------------------------------------------------
# [OFFICIAL prompt.py: PromptExplorer.run] the search loop
# ---------------------------------------------------------------------------
def run_llm4dse(ds, llm, budget=100, mode="best", seed=0, temperature_schedule=True,
                fixed_temperature=1.0):
    rng = random.Random(seed)
    result_number = result_number_for(len(ds.table))
    pragmas_possible_value = ds.pragmas_possible_value
    top = TopDesigns()
    order = []                  # [NEW] rows in evaluation order (for the ADRS curve)
    current_population = []     # every design the LLM has generated so far (official)
    stats = dict(llm_calls=0, proposed=0, unreadable=0, not_allowed=0, duplicates=0,
                 evaluated_from_llm=0, fallback=0)

    # [OFFICIAL dse.py: LMEAExplorer.run] temperature cool-down
    tu, osst_val, osst = 1.0, 0, ceil(0.1 * budget)
    empty_rounds = 0

    while len(order) < budget:  # [CHANGED] stop at a fixed budget (official: % of the space or 1 h)
        # population and fitness shown to the LLM (official)
        best_population = [ds.config_of(r) for r in top.best]
        fitness = [{k: v for k, v in ds.evaluate(r).items() if k != "valid"} for r in top.best]
        # official: `if mode == 'few-shot' and 'CoT':` is always just `mode == 'few-shot'`,
        # so only few-shot shows current_population; CoT / OPRO / best show the top designs.
        shown = current_population if mode == "few-shot" else best_population
        temperature = tu if temperature_schedule else fixed_temperature
        res = llm_process(llm, fitness, shown, pragmas_possible_value, result_number,
                          mode, temperature, seed=seed * 1000 + stats["llm_calls"])
        stats["llm_calls"] += 1
        configs, unreadable = res_to_config(res)
        stats["proposed"] += len(configs) + unreadable
        stats["unreadable"] += unreadable

        new_rows = []
        for cfg in configs:
            row, problem = ds.row_of(cfg)
            if row is None:
                stats["not_allowed"] += 1          # [NEW] invalid pragma or value: rejected
                continue
            current_population.append(ds.config_of(row))
            if row in order or row in new_rows:
                stats["duplicates"] += 1           # [CHANGED] already evaluated: not re-run
                continue
            new_rows.append(row)

        if not new_rows:                           # [NEW] avoid looping forever
            empty_rounds += 1
            if empty_rounds < 3:
                continue
            while len(new_rows) < result_number:
                r = ds.random_row(rng)
                if r not in order and r not in new_rows:
                    new_rows.append(r)
            stats["fallback"] += len(new_rows)
        else:
            stats["evaluated_from_llm"] += min(len(new_rows), budget - len(order))
        empty_rounds = 0

        for row in new_rows[:budget - len(order)]:
            result = ds.evaluate(row)              # [CHANGED] DB4HLS lookup instead of MPM
            order.append(row)
            if top.update(row, result):            # official update_best + cool-down counter
                osst_val = 0
            else:
                osst_val += 1
            if osst_val >= osst and tu >= 0.1:
                tu = round(tu - 0.1, 2)
                osst_val = 0
    return order, stats
