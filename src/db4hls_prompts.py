"""
[ADAPTED] DB4HLS versions of the four MPM-LLM4DSE prompts (few-shot, CoT, OPRO, PEODSE).

mpm_prompts.py keeps the official prompts VERBATIM (and `check_verbatim()` still proves it).
This file builds clearly separate, adapted prompts, selected with  --prompt-version db4hls.

What was adapted (and only this):
  1. Pragma names / values: the examples use THIS kernel's real pragma names and allowed
     values (from ds.pragmas_possible_value) instead of the official __PIPE__ / __TILE__ examples.
  2. Objectives: two minimisation objectives, latency (clock cycles) and area (LUTs).
  3. Fitness: a list of {'latency': .., 'LUT': ..} dictionaries, matched by position to
     current_population. NOT a scalar score (OPRO and PEODSE only; few-shot / CoT use no fitness,
     as in the official code).
  4. PEODSE only: a short, general explanation of how each pragma type present in the kernel
     tends to affect latency and area (the official PEODSE has the domain "analysis" hint
     "try to understand the relationship between pragma values and fitness").

What was NOT changed: the four-part structure (task description, high-quality examples, task
instructions, solution-generation example), the <start>{...}<end> answer format, the user
message templates (HUMAN_NO_FITNESS / HUMAN_WITH_FITNESS from mpm_prompts.py), and the
methodological differences between the four strategies:
    few-shot : examples + instructions, no fitness, no worked process
    CoT      : few-shot + a worked "example process" (no fitness)
    OPRO     : fitness feedback + instructions, no worked process
    PEODSE   : fitness feedback + pragma-impact explanation + worked example process

All numbers shown in the examples are SYNTHETIC (invented to show the format). No QoR value of
any real design is read to build a prompt, so prompts cannot leak information. Real feedback
(the top-10 designs and their measured QoR) only ever arrives in the user message, and only
for designs the run has already evaluated.
"""

import hashlib
import random

# ---------------------------------------------------------------------------------------------
# Small helpers that build STRUCTURALLY CORRECT synthetic examples for one kernel
# ---------------------------------------------------------------------------------------------


def _rng_for(pragmas_possible_value):
    """Deterministic RNG (SHA-256 of the pragma names), so the same kernel always gets the same prompt."""
    key = "|".join(pragmas_possible_value).encode()
    return random.Random(int(hashlib.sha256(key).hexdigest()[:12], 16))


def _random_config(pragmas_possible_value, rng):
    """One configuration with EVERY pragma set to an allowed value (tied groups are one entry already)."""
    return {k: rng.choice(v) for k, v in pragmas_possible_value.items()}


def _edit(config, pragmas_possible_value, rng, n_changes=2):
    """Copy of `config` with `n_changes` pragmas moved to a different allowed value."""
    new = dict(config)
    changeable = [k for k, v in pragmas_possible_value.items() if len(v) > 1]
    for k in rng.sample(changeable, min(n_changes, len(changeable))):
        new[k] = rng.choice([x for x in pragmas_possible_value[k] if x != config[k]])
    return new


def _solution_lines(configs, numbered_prefix="solution_"):
    return "\n".join(f"{numbered_prefix}{i + 1} = <start>{c}<end>" for i, c in enumerate(configs))


def _wrong_examples(good_config, pragmas_possible_value):
    """Three typical mistakes made visible: a broken pragma name, a value outside its domain,
    a missing pragma."""
    names = list(pragmas_possible_value)
    broken_name = {(("(" + k) if i == 0 else k): v for i, (k, v) in enumerate(good_config.items())}
    bad_value = dict(good_config)
    bad_value[names[-1]] = "maybe"      # no pragma of any kernel has this value
    missing = {k: v for k, v in good_config.items() if k != names[0]}
    return [broken_name, bad_value, missing]


# ---------------------------------------------------------------------------------------------
# Text blocks
# ---------------------------------------------------------------------------------------------
TASK_DESCRIPTION = """|----Description of problem and solution properties----|
                You are addressing a hardware design space exploration (DSE) problem for High-Level Synthesis (HLS) on an FPGA.
                A design configuration sets one value for every pragma (HLS directive) of a C kernel. There are two objectives and BOTH are minimized:
                  - latency, measured in clock cycles (lower = faster)
                  - area, measured in FPGA LUTs (lower = smaller)
                The objectives conflict: a configuration with lower latency is not necessarily better if it needs far more hardware area.
                A configuration A dominates B when A is no worse than B in both objectives and strictly better in at least one.
                Two configurations that trade latency against area differently can both be non-dominated.
                Your task is to find the Pareto configurations (the non-dominated set): no other configuration in the search space has simultaneously lower latency and lower area.
                You only GENERATE pragma configurations. You do NOT predict latency or LUT values. After your answer, each new configuration is looked up in a database of recorded synthesis results and the measurements are given back to you in the next round.
                The following are the possible values for each pragma, the number of solutions to return and the answer format.
                pragmas_possible_values = {pragma_1:possible_values_1,...,pragma_k:possible_values_k}
                solution = <start>{pragma_1:values_1_1,...,pragma_k:values_k_1}<end>
                Every solution must contain ALL pragmas, each with exactly one of its allowed values.
                result_number = N"""

FITNESS_DESCRIPTION = """
                current_population = [configuration_1,...,configuration_n]   (configurations that were already measured)
                fitness = [{'latency': latency_1, 'LUT': LUT_1},...,{'latency': latency_n, 'LUT': LUT_n}]
                fitness[i] holds the MEASURED result of current_population[i] (same order, same length).
                Lower latency is better and lower LUT is better. These are raw measurements, not scores to maximize.
                Compare configurations with the dominance rule above: a measured design is only interesting if no other measured design is at least as good in both values."""

# What each pragma type tends to do. General hardware tendencies, NOT guaranteed rules:
# the measurements in `fitness` decide.
PRAGMA_IMPACT = {
    "unroll": ("Loop unrolling (unroll[...]): a larger unroll factor lets several loop iterations run in parallel, which "
               "usually lowers latency, but it also duplicates hardware (more LUTs) and needs more memory bandwidth, "
               "so the gain stops when memory ports are the bottleneck."),
    "partition_factor": ("Array partition factor (partition_factor[...]): splitting an array into more memory banks allows "
                         "more parallel reads/writes and can unlock the speed-up of unrolling, but larger factors cost more "
                         "hardware. A large factor without matching unrolling mostly wastes area."),
    "partition_type": ("Array partition type (partition_type[...]): 'block' splits an array into contiguous chunks, 'cyclic' "
                       "interleaves consecutive elements across banks. Neither is always better: it depends on the access "
                       "pattern of the loops, so compare their measured results."),
    "inline": ("Function inlining (inline[...]): 'on' merges a function into its caller, which removes call overhead and "
               "allows more optimization across the boundary, but may duplicate the function's hardware (more LUTs); "
               "'off' keeps one shared copy."),
    "resource": ("Memory resource (resource[...]): the chosen memory/storage core changes the number of ports, access "
                 "behaviour and what hardware is used, so it can change both latency and resource use."),
    "tied_factor": ("Tied directive groups (tied_factor[...]): several directives that must always use the same factor are "
                    "merged into one entry; changing it changes all of them at once, so its effect on area is larger."),
    "pipeline": ("Pipelining (pipeline[...]): overlapping loop iterations usually lowers latency at some area cost."),
    "clock_ns": ("Clock period (clock_ns): a shorter period can speed up execution but may need more hardware."),
}


def _pragma_impact_text(pragmas_possible_value):
    """Explanations ONLY for the pragma types this kernel actually has."""
    kinds = []
    for name in pragmas_possible_value:
        kind = name.split("[")[0]
        if kind in PRAGMA_IMPACT and kind not in kinds:
            kinds.append(kind)
    lines = ["|----Effect of the pragma types in this kernel (general tendencies, not guaranteed rules)----|"]
    lines += ["                " + PRAGMA_IMPACT[k] for k in kinds]
    lines.append("                The measured values in fitness decide: use these tendencies only as hints for what to try next.")
    return "\n".join(lines)


WRONG_HEADER = "Examples of incorrectly generated solutions："
INVALID_ID = "Solutions containing invalid identifiers like <\\start> and <\\end> will be deemed invalid."

INSTR_FIRST = ("First, if the content of current_population is empty, initialize the method based on the values of "
               "pragmas_possible_values and result_number.")


def _instructions(mode):
    """Task instructions: same wording as the official prompt of each mode."""
    if mode == "few-shot":
        return ["Otherwise, generate potentially better configurations based on the current population.",
                "Finally, return the generated solution and the number of generated solutions is limited to the value of result_number.",
                "Please display the complete returned results without any omissions, and show each solution separately.",
                "You do not need to provide any thought process or analysis process.",
                "And the provided solution must be enclosed with <start> and <end> before and after."]
    if mode == "CoT":
        return ["Otherwise, generate potentially better configurations based on the current population.",
                "Finally, return the generated solution and the number of generated solutions is limited to the value of result_number.",
                "And the provided solution must be enclosed with <start> and <end> before and after."]
    if mode == "OPRO":
        return ["Otherwise, generate potentially better configurations based on the current population and corresponding fitness.",
                "Finally, return the generated solution and the number of generated solutions is limited to the value of result_number.",
                "Please display the complete returned results without any omissions, and show each solution separately.",
                "You do not need to provide any thought process or analysis process.",
                "And the provided solution must be enclosed with <start> and <end> before and after."]
    # PEODSE ("best")
    return ["Otherwise, generate potentially better configurations based on the current population and corresponding fitness.",
            "Finally, return the generated solution and the number of generated solutions is limited to the value of result_number.",
            "Please display the complete returned results without any omissions, and show each solution separately.",
            "List the generated solutions together without adding other headings.",
            "And the provided solution must be enclosed with <start> and <end> before and after."]


def _worked_example(mode, pragmas_possible_value, rng):
    """The 'example process of generating new solutions' of CoT and PEODSE, on this kernel."""
    base = _random_config(pragmas_possible_value, rng)
    other = _edit(base, pragmas_possible_value, rng, n_changes=3)
    names = [k for k, v in pragmas_possible_value.items() if len(v) > 1]
    changed = [k for k in names if base[k] != other[k]][:2] or names[:1]
    answers = [_edit(rng.choice([base, other]), pragmas_possible_value, rng, n_changes=2) for _ in range(5)]
    lines = ["|----Example process of generating new solutions (SYNTHETIC example: the numbers are invented to show the format, they are not measurements)----|",
             f"                pragmas_possible_values = {pragmas_possible_value}",
             f"                current_solutions = {[base, other]}"]
    if mode == "best":
        lines.append("                fitness = [{'latency': 41000, 'LUT': 9200}, {'latency': 12500, 'LUT': 18400}]")
    lines += ["                result_number = 5",
              "                First, check current_solutions to determine whether current_solutions is empty. ",
              '                There are two solutions in the "current_solutions" here. ',
              "                Then, make a selection based on the possible values corresponding to each pragmas in pragmas_possible_values. ",
              f"                For example, '{changed[0]}' has {len(pragmas_possible_value[changed[0]])} options, so the solutions we generate can modify the value of '{changed[0]}'. "]
    if mode == "best":
        lines += ["                In addition, try to understand the relationship between the different pragmas values in fitness and solutions.",
                  "                Here the second solution has lower latency but needs more LUTs than the first one, so neither dominates the other: both are worth building on."]
    lines.append("                Finally, the generated results will be returned in the following form:")
    lines += [f"                {i + 1}.<start>{a}<end>" for i, a in enumerate(answers)]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Public function used by llm4dse.llm_process()
# ---------------------------------------------------------------------------------------------
def build_system_prompt(mode, pragmas_possible_value):
    """System prompt for `mode` in {'few-shot', 'CoT', 'OPRO', 'best'} on the given kernel."""
    rng = _rng_for(pragmas_possible_value)
    examples = [_random_config(pragmas_possible_value, rng) for _ in range(3)]
    parts = [TASK_DESCRIPTION]
    if mode in ("OPRO", "best"):
        parts.append(FITNESS_DESCRIPTION)
    if mode == "best":
        parts.append(_pragma_impact_text(pragmas_possible_value))
    parts.append("|----In-context examples (SYNTHETIC: valid configurations of THIS kernel, not measured results)----|\n"
                 "                The examples of pragmas_possible_values and solution are as follows:\n"
                 f"                pragmas_possible_values = {pragmas_possible_value}\n"
                 + "\n".join("                " + line for line in _solution_lines(examples).splitlines()))
    wrong = _wrong_examples(examples[0], pragmas_possible_value)
    parts.append("                " + WRONG_HEADER + "\n"
                 + "\n".join("                " + line for line in _solution_lines(wrong).splitlines())
                 + "\n                " + INVALID_ID)
    parts.append("|----Task instructions----|\n                Please follow the instruction step-by-step to generate new design configurations:\n"
                 "                " + INSTR_FIRST + "\n"
                 + "\n".join("                " + line for line in _instructions(mode)))
    if mode in ("CoT", "best"):
        parts.append(_worked_example(mode, pragmas_possible_value, rng))
    return "\n".join(parts) + "\n"
