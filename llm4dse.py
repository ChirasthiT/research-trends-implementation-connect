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

from db4hls_prompts import build_system_prompt
from evaluator import BudgetExhausted
from mpm_prompts import HUMAN_NO_FITNESS, HUMAN_WITH_FITNESS, SYSTEM_PROMPTS

PROMPT_VERSIONS = ("original", "db4hls")
TEMPERATURE_POLICIES = ("cooldown", "fixed")

NUM_TOP_DESIGNS = 10  # [OFFICIAL dse.py: Explorer.__init__] self.num_top_designs = 10


# ---------------------------------------------------------------------------
# [OFFICIAL prompt.py: llm_process] choose the system prompt and user template by mode
# ---------------------------------------------------------------------------
def llm_process(llm, fitness, current_population, pragmas_possible_value, result_number,
                mode, temperature, seed=0, prompt_version="original"):
    if prompt_version == "original":
        system = SYSTEM_PROMPTS[mode]                      # verbatim official prompt (mpm_prompts.py)
    else:                                                  # [ADAPTED] DB4HLS prompt (db4hls_prompts.py)
        system = build_system_prompt(mode, pragmas_possible_value)
    # the user message is the official template in both versions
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
    # [FIX] gpt-oss sometimes closes a design with "</end>" instead of "<end>" (63 of 1556 designs in
    # the saved Groq replies). The official parser drops those lines, so a correct design was thrown
    # away. The slash is accepted as the same end marker; nothing else about the format is relaxed.
    res = res.replace('</end>', '<end>').split('\n')
    res = [i for i in res if i.find('<start>') != -1 and i.find('<end>') != -1]
    configs, unreadable = [], 0
    for i in res:
        try:
            text = ('{' + i.split('{')[1]).split('}')[0] + '}'
            config = ast.literal_eval(text)          # [CHANGED] eval() -> safe literal_eval()
            if not isinstance(config, dict):         # [FIX] "{1, 2}" parses to a set: not a configuration
                raise ValueError("not a dictionary")
            configs.append(config)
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


def spread(indices, k):
    """[NEW] k items evenly spaced along a list sorted by latency, keeping both ends
    (the fastest design and the slowest, smallest one)."""
    if len(indices) <= k:
        return indices
    if k == 1:
        return indices[:1]
    return [indices[round(i * (len(indices) - 1) / (k - 1))] for i in range(k)]


class TopDesigns:
    """[OFFICIAL dse.py: Explorer.update_best] keeps the best NUM_TOP_DESIGNS designs and
    returns True when a new design enters them.
    [CHANGED] The official code ranks by one 'quality' number (max of 1/log2-speedup and
    1/area-score, tuned to its predictor's scaling). Here designs are ranked by Pareto
    dominance on the two real objectives the paper optimizes: latency and LUTs.

    memory="fastest": within one Pareto rank, the lowest-latency designs are kept (default).
    memory="spread":  [NEW, our modification] when a rank has more designs than there are free
                      places, they are picked evenly along it, so small designs stay visible."""

    def __init__(self, memory="fastest"):
        assert memory in ("fastest", "spread")
        self.memory = memory
        self.valid = []    # (row, latency, LUT) of every valid evaluated design
        self.best = []     # rows of the current top designs

    def update(self, row, result):
        if not result["valid"]:
            return False
        self.valid.append((row, result["latency"], result["LUT"]))
        ranks = pareto_ranks([(lat, lut) for _, lat, lut in self.valid])
        order = sorted(range(len(self.valid)), key=lambda i: (ranks[i], self.valid[i][1]))
        before = set(self.best)
        if self.memory == "spread":
            chosen = []
            for rank in sorted(set(ranks)):
                tier = [i for i in order if ranks[i] == rank]
                chosen += spread(tier, NUM_TOP_DESIGNS - len(chosen))
                if len(chosen) == NUM_TOP_DESIGNS:
                    break
        else:
            chosen = order[:NUM_TOP_DESIGNS]
        self.best = [self.valid[i][0] for i in chosen]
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
def run_llm4dse(space, llm, budget=100, mode="best", seed=0, temperature_policy="cooldown",
                fixed_temperature=1.0, memory="fastest", prompt_version="original"):
    """The LLM4DSE loop. `space` is a BudgetedSpace: it is the only way to read QoR, and it
    refuses to hand out more than `budget` different designs.

    temperature_policy:
      "cooldown" [default, unchanged from the first reproduction] the temperature falls from 1.0
                 by 0.1 whenever no new top-10 design appeared for ceil(0.1*budget) evaluations.
                 This is the policy of the official LMEAExplorer (dse.py), which we apply to the
                 four prompt modes.
      "fixed"    [OFFICIAL PromptExplorer] one constant temperature (FLAGS.temperature in the
                 official code; its value is not in the repository, so `fixed_temperature`).
    """
    assert temperature_policy in TEMPERATURE_POLICIES and prompt_version in PROMPT_VERSIONS
    rng = random.Random(seed)
    result_number = result_number_for(space.space_size)
    pragmas_possible_value = space.pragmas_possible_value
    top = TopDesigns(memory)
    current_population = []     # every valid-format design the LLM has generated so far (official)
    stats = dict(llm_calls=0, proposed=0, unreadable=0, not_allowed=0, duplicates=0,
                 evaluated_from_llm=0, fallback=0, infeasible_evaluated=0)

    # [OFFICIAL dse.py: LMEAExplorer.run] temperature cool-down
    tu, osst_val, osst = 1.0, 0, ceil(0.1 * budget)
    empty_rounds = 0

    try:
        while space.n_evaluated < budget:  # [CHANGED] stop at a fixed budget (official: % of the space or 1 h)
            # population and fitness shown to the LLM (official). Both come from `top.best`, so
            # fitness[i] always belongs to best_population[i]. These designs were already
            # evaluated, so reading them again from the cache costs no budget.
            best_population = [space.config_of(r) for r in top.best]
            fitness = [{k: v for k, v in space.evaluate(r).items() if k != "valid"} for r in top.best]
            assert len(best_population) == len(fitness)
            # official: `if mode == 'few-shot' and 'CoT':` is always just `mode == 'few-shot'`,
            # so only few-shot shows current_population; CoT / OPRO / best show the top designs.
            # We follow the code LITERALLY (documented in CHANGES.md).
            shown = current_population if mode == "few-shot" else best_population
            temperature = tu if temperature_policy == "cooldown" else fixed_temperature
            res = llm_process(llm, fitness, shown, pragmas_possible_value, result_number,
                              mode, temperature, seed=seed * 1000 + stats["llm_calls"],
                              prompt_version=prompt_version)
            stats["llm_calls"] += 1
            configs, unreadable = res_to_config(res)
            stats["proposed"] += len(configs) + unreadable
            stats["unreadable"] += unreadable

            new_rows = []
            for cfg in configs:
                row, problem = space.row_of(cfg)
                if row is None:
                    stats["not_allowed"] += 1          # [NEW] invalid pragma or value: rejected, costs nothing
                    continue
                current_population.append(space.config_of(row))
                if space.has_evaluated(row) or row in new_rows:
                    stats["duplicates"] += 1           # [CHANGED] already evaluated: not re-run, no budget
                    continue
                new_rows.append(row)

            if not new_rows:                           # [NEW] avoid looping forever
                empty_rounds += 1
                if empty_rounds < 3:
                    continue
                while len(new_rows) < result_number:
                    r = space.random_unevaluated_row(rng)
                    if r is None:
                        break
                    if r not in new_rows:
                        new_rows.append(r)
                if not new_rows:
                    break                              # the whole space was evaluated
                stats["fallback"] += len(new_rows)
            else:
                stats["evaluated_from_llm"] += min(len(new_rows), budget - space.n_evaluated)
            empty_rounds = 0

            for row in new_rows[:budget - space.n_evaluated]:
                result = space.evaluate(row)           # [CHANGED] DB4HLS lookup instead of MPM
                if not result["valid"]:
                    stats["infeasible_evaluated"] += 1
                if top.update(row, result):            # official update_best + cool-down counter
                    osst_val = 0
                else:
                    osst_val += 1
                if osst_val >= osst and tu >= 0.1:
                    tu = round(tu - 0.1, 2)
                    osst_val = 0
    except BudgetExhausted:
        pass
    return list(space.order), stats
