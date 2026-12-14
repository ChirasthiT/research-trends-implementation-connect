"""
[NEW INFRASTRUCTURE] One shared, budget-enforcing view of a DB4HLS design space.

Why this file exists
--------------------
Every optimizer (LLM4DSE, GA, SA, ACO, random) must be allowed to look at the recorded
QoR (latency / LUT) of AT MOST `budget` different designs. The old code let each method
call `DesignSpace.evaluate()` freely, so "one evaluation" meant slightly different things
in different places (for example the GA looked up its whole population even when fewer
evaluation slots were left).

`BudgetedSpace` fixes that by being the ONLY object an optimizer receives:

  * It never exposes the DB4HLS DataFrame (`ds.table`) nor the true Pareto front, so an
    optimizer cannot read the QoR of designs it has not paid for.
  * `evaluate(row)` returns the QoR of a design. The FIRST time a design is looked up it
    costs one unit of budget (also when the design turns out to be infeasible, and also when
    SA later rejects it). Looking up the same design again is free (cached).
  * When the budget is used up, the next *new* lookup raises `BudgetExhausted`, and the
    QoR of that design is never read.
  * Malformed LLM proposals (bad names, bad values, not a dict ...) never reach
    `evaluate()`. `row_of()` rejects them first, so they cost nothing and are counted
    separately by the caller.

The ADRS score is computed afterwards from `space.order` (the evaluation order) using the
full database. That happens in run.py, outside the optimizers.
"""


class BudgetExhausted(Exception):
    """Raised when an optimizer asks for the QoR of one design more than the budget allows."""


class BudgetedSpace:
    def __init__(self, design_space, budget):
        self._ds = design_space            # private on purpose: optimizers must not touch the table
        self.budget = int(budget)
        self.kernel = design_space.kernel
        self.names = list(design_space.names)
        self.pragmas_possible_value = design_space.pragmas_possible_value
        self.space_size = len(design_space.table)   # size of the design space (not QoR data)
        self.order = []                    # rows in the order they were evaluated (for ADRS curve)
        self._cache = {}                   # row -> QoR dict, only for designs already paid for

    # ---- information that does NOT reveal any QoR ------------------------------------
    def config_of(self, row):
        """Row index -> {pragma: value}."""
        return self._ds.config_of(row)

    def row_of(self, config):
        """{pragma: value} -> (row, None) or (None, reason).

        Never raises: anything that is not a dict, has unhashable values, misses a pragma
        or uses a value outside the allowed domain is simply reported as invalid.
        """
        if not isinstance(config, dict):
            return None, "not a dictionary"
        try:
            return self._ds.row_of(config)
        except Exception as error:         # e.g. weird value types
            return None, f"unreadable configuration ({type(error).__name__})"

    def random_row(self, rng):
        """A uniformly random design (its QoR is NOT read)."""
        return rng.randrange(self.space_size)

    def random_unevaluated_row(self, rng, attempts=10000):
        """A random design that has not been evaluated yet, or None if none was found."""
        if len(self._cache) >= self.space_size:
            return None
        for _ in range(attempts):
            row = rng.randrange(self.space_size)
            if row not in self._cache:
                return row
        return None

    # ---- budget bookkeeping ------------------------------------------------------------
    @property
    def n_evaluated(self):
        return len(self.order)

    @property
    def remaining(self):
        return self.budget - len(self.order)

    def has_evaluated(self, row):
        return row in self._cache

    # ---- the only way to read QoR --------------------------------------------------------
    def evaluate(self, row):
        """QoR of one design: {'latency', 'LUT', 'valid'}. Costs 1 budget unit the first time."""
        if row in self._cache:
            return dict(self._cache[row])
        if len(self.order) >= self.budget:
            raise BudgetExhausted(f"budget of {self.budget} unique designs is used up")
        result = self._ds.evaluate(row)    # the DB4HLS lookup (replaces the MPM predictor)
        self._cache[row] = result
        self.order.append(row)
        return dict(result)


def check_budget(space):
    """Sanity check used by run.py and the tests: no duplicates, never above budget."""
    assert len(space.order) <= space.budget, "more designs evaluated than the budget"
    assert len(set(space.order)) == len(space.order), "a design was charged twice"
    return True
