"""Feasible-sequence planner.

State space: which version of each component is *active* (bitmask) and
which unpacked copies currently occupy disk (set of (component, side)).
Three moves exist:

* ``unpack``   — stage a copy from the bundle onto disk (needs capacity)
* ``activate`` — switch a component to an already-unpacked copy; only
                 allowed when the resulting *active* combination satisfies
                 every compatibility window.  This gate is what keeps any
                 power-loss restart runnable: the active combination is
                 valid before, during and after every step.
* ``cleanup``  — delete an unpacked copy that is not currently active

Breadth-first search yields a shortest sequence.  Because activation is
gated on compatibility, every prefix of the emitted plan — in particular
the window between an activation and the cleanup of the copy it retires,
which is exactly where a power cut would strand the site — reboots into
a runnable combination.
"""

from __future__ import annotations

from collections import deque

from .model import SIDES, ManifestError

UNPACK = "unpack"
ACTIVATE = "activate"
CLEANUP = "cleanup"

_DEFAULT_NODE_CAP = 2_000_000


class SearchLimitExceeded(RuntimeError):
    """The state space grew past the configured cap; search was abandoned."""


class Action:
    __slots__ = ("op", "component", "side")

    def __init__(self, op, component, side):
        self.op = op
        self.component = component
        self.side = side

    def describe(self, manifest):
        comp = manifest.components[self.component]
        return f"{self.op:<8} {comp.name} {comp.version(self.side)}"

    def __repr__(self):
        return f"Action({self.op}, c{self.component}, s{self.side})"


class Plan:
    """An ordered, replayable sequence of actions from start to goal."""

    def __init__(self, manifest, direction, start_bits, goal_bits, steps):
        self.manifest = manifest
        self.direction = direction
        self.start_bits = start_bits
        self.goal_bits = goal_bits
        self.steps = list(steps)
        self.peak_disk_mb, self.peak_copies = self._peaks()

    def _peaks(self):
        n = len(self.manifest.components)
        unpacked = {(i, (self.start_bits >> i) & 1) for i in range(n)}
        peak_mb = self._usage(unpacked)
        peak_n = len(unpacked)
        for act in self.steps:
            if act.op == UNPACK:
                unpacked.add((act.component, act.side))
            elif act.op == CLEANUP:
                unpacked.discard((act.component, act.side))
            peak_mb = max(peak_mb, self._usage(unpacked))
            peak_n = max(peak_n, len(unpacked))
        return peak_mb, peak_n

    def _usage(self, unpacked):
        return sum(self.manifest.components[i].size(s) for i, s in unpacked)

    def to_dict(self):
        manifest = self.manifest
        return {
            "direction": self.direction,
            "from": manifest.config_dict(self.start_bits),
            "to": manifest.config_dict(self.goal_bits),
            "steps": [
                {
                    "seq": seq,
                    "op": act.op,
                    "component": manifest.components[act.component].name,
                    "version": str(manifest.components[act.component].version(act.side)),
                }
                for seq, act in enumerate(self.steps, 1)
            ],
            "peak_disk_mb": self.peak_disk_mb,
            "peak_copies": self.peak_copies,
        }

    @classmethod
    def from_dict(cls, manifest, data):
        start = manifest.bits_from_config(data["from"])
        goal = manifest.bits_from_config(data["to"])
        steps = []
        for raw in data["steps"]:
            ci = manifest.index[raw["component"]]
            side = manifest.components[ci].side_of_version(raw["version"])
            if raw["op"] not in (UNPACK, ACTIVATE, CLEANUP):
                raise ManifestError(f"unknown plan op {raw['op']!r}")
            steps.append(Action(raw["op"], ci, side))
        return cls(manifest, data.get("direction", "custom"), start, goal, steps)


def solve(manifest, start_bits, goal_bits, max_mb=None, max_copies=None,
          node_cap=_DEFAULT_NODE_CAP, direction="custom"):
    """Shortest feasible sequence from ``start_bits`` to ``goal_bits``.

    ``max_mb`` / ``max_copies`` cap simultaneously unpacked content;
    ``None`` means unbounded.  Returns a :class:`Plan` or ``None`` when
    no sequence exists under the given limits.
    """
    n = len(manifest.components)
    if not manifest.compatible(start_bits):
        raise ManifestError(
            "start configuration violates compatibility windows: "
            + "; ".join(manifest.violated(start_bits))
        )
    sizes = {(i, s): comp.size(s)
             for i, comp in enumerate(manifest.components) for s in SIDES}

    def used_mb(unpacked):
        return sum(sizes[key] for key in unpacked)

    start_unpacked = frozenset((i, (start_bits >> i) & 1) for i in range(n))
    goal_unpacked = frozenset((i, (goal_bits >> i) & 1) for i in range(n))
    start = (start_bits, start_unpacked)
    if start_bits == goal_bits and start_unpacked == goal_unpacked:
        return Plan(manifest, direction, start_bits, goal_bits, [])

    parents = {start: None}
    queue = deque([start])
    while queue:
        if len(parents) > node_cap:
            raise SearchLimitExceeded(
                f"state space exceeded {node_cap} nodes; too many components?"
            )
        bits, unpacked = queue.popleft()
        if bits == goal_bits and unpacked == goal_unpacked:
            return Plan(manifest, direction, start_bits, goal_bits,
                        _reconstruct(parents, start, (bits, unpacked)))
        for action, nbits, nunpacked in _successors(
                manifest, bits, unpacked, goal_bits, sizes, used_mb,
                max_mb, max_copies):
            state = (nbits, nunpacked)
            if state not in parents:
                parents[state] = ((bits, unpacked), action)
                queue.append(state)
    return None


def _successors(manifest, bits, unpacked, goal_bits, sizes, used_mb,
                max_mb, max_copies):
    """Generate moves.  Order biases the *shortest* plan BFS finds toward
    low disk usage: activate and cleanup before staging new copies."""
    n = len(manifest.components)
    # 1. activate a staged copy (gated on the compatibility windows)
    for i in range(n):
        other = ((bits >> i) & 1) ^ 1
        if (i, other) in unpacked:
            nbits = bits ^ (1 << i)
            if manifest.compatible(nbits):
                yield Action(ACTIVATE, i, other), nbits, unpacked
    # 2. retire copies nothing is running (frees capacity early)
    for key in sorted(unpacked):
        i, s = key
        if s != (bits >> i) & 1:
            yield Action(CLEANUP, i, s), bits, unpacked - {key}
    # 3. stage a copy from the bundle — goal side first
    for want_goal in (True, False):
        for i in range(n):
            goal_side = (goal_bits >> i) & 1
            for s in SIDES:
                if (s == goal_side) != want_goal:
                    continue
                if (i, s) in unpacked:
                    continue
                nunpacked = unpacked | {(i, s)}
                if max_copies is not None and len(nunpacked) > max_copies:
                    continue
                if max_mb is not None and used_mb(nunpacked) > max_mb:
                    continue
                yield Action(UNPACK, i, s), bits, nunpacked


def _reconstruct(parents, start, goal):
    steps = []
    state = goal
    while state != start:
        prev, action = parents[state]
        steps.append(action)
        state = prev
    steps.reverse()
    return steps


# ---------------------------------------------------------------------------
# Diagnosis: when no sequence exists, say *what* is blocking.
# ---------------------------------------------------------------------------

class Diagnosis:
    """Outcome of :func:`diagnose`.

    ``kind`` is one of ``"ok"`` (a plan exists), ``"disk"`` (the site's
    storage limits block an otherwise feasible migration) or
    ``"compatibility"`` (no activation order satisfies the windows, even
    with unlimited storage).
    """

    def __init__(self, kind, summary=""):
        self.kind = kind
        self.summary = summary
        self.plan = None
        # disk-block details
        self.min_copies = None
        self.min_disk_mb = None
        self.limiting = []
        # compatibility-block details
        self.stuck = []
        self.blocking = {}
        self.cycles = []
        self.goal_violations = []
        self.reachable = None
        self.total_configs = None

    def to_dict(self):
        return {
            "kind": self.kind,
            "summary": self.summary,
            "min_copies": self.min_copies,
            "min_disk_mb": self.min_disk_mb,
            "limiting": self.limiting,
            "stuck": self.stuck,
            "blocking": self.blocking,
            "cycles": self.cycles,
            "goal_violations": self.goal_violations,
            "reachable": self.reachable,
            "total_configs": self.total_configs,
        }


def diagnose(manifest, start_bits, goal_bits, direction="custom"):
    """Plan, and if impossible explain whether disk or compatibility blocks."""
    plan = solve(manifest, start_bits, goal_bits,
                 max_mb=manifest.disk_budget_mb,
                 max_copies=manifest.max_unpacked_copies,
                 direction=direction)
    if plan is not None:
        result = Diagnosis("ok", "feasible sequence found")
        result.plan = plan
        return result

    free = solve(manifest, start_bits, goal_bits, direction=direction)
    if free is None:
        result = Diagnosis("compatibility",
                           "no activation order reaches the target, "
                           "even with unlimited storage")
        _fill_compat_analysis(manifest, start_bits, goal_bits, result)
        return result

    result = Diagnosis("disk", "a sequence exists with relaxed storage; "
                               "the site's limits block it")
    _fill_disk_analysis(manifest, start_bits, goal_bits, result)
    return result


def _fill_disk_analysis(manifest, start_bits, goal_bits, result):
    n = len(manifest.components)
    real_mb = manifest.disk_budget_mb
    real_copies = manifest.max_unpacked_copies

    copies_bind = False
    if real_copies is not None:
        # Would unlimited MB with the real copy limit still fail?
        if solve(manifest, start_bits, goal_bits, max_copies=real_copies) is None:
            copies_bind = True
            need, _ = _min_copies(manifest, start_bits, goal_bits,
                                  max_mb=real_mb, current=real_copies)
            result.min_copies = need
            if need is not None:
                result.limiting.append(
                    f"unpacked-copy limit: {real_copies} allowed, "
                    f"at least {need} needed (one staging slot beyond the "
                    f"{n} running copies)"
                )
            else:
                result.limiting.append(
                    f"unpacked-copy limit {real_copies} is too small; even "
                    f"{2 * n} copies do not suffice under the disk budget"
                )

    mb_binds = False
    if real_mb is not None:
        # Would unlimited copies with the real MB budget still fail?
        if solve(manifest, start_bits, goal_bits, max_mb=real_mb) is None:
            mb_binds = True
            need, plan = _min_disk(manifest, start_bits, goal_bits,
                                   max_copies=real_copies, current=real_mb)
            result.min_disk_mb = need
            if need is not None:
                result.limiting.append(
                    f"disk budget: {real_mb} MB allowed, at least {need} MB "
                    f"needed (shortfall {need - real_mb} MB)"
                )
            else:
                result.limiting.append(
                    f"disk budget {real_mb} MB is too small and cannot be "
                    f"fixed without also raising the copy limit"
                )

    if not copies_bind and not mb_binds:
        # Each limit alone is satisfiable but together they are not.
        need_c, _ = _min_copies(manifest, start_bits, goal_bits,
                                max_mb=None, current=real_copies)
        need_mb, _ = _min_disk(manifest, start_bits, goal_bits,
                               max_copies=None, current=real_mb)
        result.limiting.append(
            "the two limits interact: each is sufficient on its own, "
            "together they are not — raise the copy limit above "
            f"{need_c} or the disk budget above {need_mb} MB, or both a little"
        )
        result.min_copies = need_c
        result.min_disk_mb = need_mb


def _min_copies(manifest, start_bits, goal_bits, max_mb, current):
    n = len(manifest.components)
    first = max(n + 1, (current + 1) if current is not None else n + 1)
    for copies in range(first, 2 * n + 1):
        plan = solve(manifest, start_bits, goal_bits,
                     max_mb=max_mb, max_copies=copies)
        if plan is not None:
            return copies, plan
    return None, None


def _min_disk(manifest, start_bits, goal_bits, max_copies, current):
    total = sum(comp.size(s) for comp in manifest.components for s in SIDES)
    if solve(manifest, start_bits, goal_bits,
             max_mb=total, max_copies=max_copies) is None:
        return None, None
    lo = current if current is not None else 0  # known infeasible
    hi = total                                  # known feasible
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if solve(manifest, start_bits, goal_bits,
                 max_mb=mid, max_copies=max_copies) is not None:
            hi = mid
        else:
            lo = mid
    return hi, solve(manifest, start_bits, goal_bits,
                     max_mb=hi, max_copies=max_copies)


def _fill_compat_analysis(manifest, start_bits, goal_bits, result):
    n = len(manifest.components)
    result.total_configs = 1 << n
    if not manifest.compatible(goal_bits):
        result.goal_violations = manifest.violated(goal_bits)
        result.summary = ("the target combination itself violates "
                          "compatibility windows")

    reachable = _reachable_configs(manifest, start_bits)
    result.reachable = len(reachable)

    goal_bit = lambda bits, i: (bits >> i) & 1
    stuck = [i for i in range(n)
             if all(goal_bit(r, i) != goal_bit(goal_bits, i) for r in reachable)]
    result.stuck = [manifest.components[i].name for i in stuck]

    # Which windows block a goal-ward flip, evaluated at every reachable
    # combination where that flip is attempted?
    blocking_rules = {i: set() for i in range(n)}
    blocking_text = {i: set() for i in range(n)}
    for bits in reachable:
        for i in range(n):
            if goal_bit(bits, i) == goal_bit(goal_bits, i):
                continue
            flipped = bits ^ (1 << i)
            if manifest.compatible(flipped):
                continue
            for rule, dep in manifest.violated_pairs(flipped):
                blocking_rules[i].add(id(rule))
                blocking_text[i].add(
                    f"{rule.describe()} — but {dep} is "
                    f"{manifest.version_of(dep, flipped)}"
                )
    interesting = stuck or [i for i in range(n) if blocking_text[i]]
    result.blocking = {
        manifest.components[i].name: sorted(blocking_text[i])
        for i in interesting if blocking_text[i]
    }

    # Deadlock cycles among stuck components: i waits on j when a window
    # blocking i's flip involves j.
    rule_by_id = {id(rule): rule for rule in manifest.rules}
    edges = {i: set() for i in stuck}
    for i in stuck:
        for rule_id in blocking_rules[i]:
            rule = rule_by_id[rule_id]
            involved = set(rule.requires)
            if rule.when_component:
                involved.add(rule.when_component)
            involved.discard(manifest.components[i].name)
            for name in involved:
                j = manifest.index[name]
                if j in stuck:
                    edges[i].add(j)
    result.cycles = [
        [manifest.components[i].name for i in cycle]
        for cycle in _cycles(stuck, edges)
    ]


def _reachable_configs(manifest, start_bits):
    """All active-version combinations reachable ignoring storage limits."""
    n = len(manifest.components)
    seen = {start_bits}
    queue = deque([start_bits])
    while queue:
        bits = queue.popleft()
        for i in range(n):
            flipped = bits ^ (1 << i)
            if flipped not in seen and manifest.compatible(flipped):
                seen.add(flipped)
                queue.append(flipped)
    return seen


def _cycles(nodes, edges):
    """Strongly connected components of size > 1 (or with a self-loop)."""
    def reaches(start):
        seen = set()
        stack = [start]
        while stack:
            node = stack.pop()
            for nxt in edges.get(node, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    reach = {u: reaches(u) for u in nodes}
    cycles = []
    assigned = set()
    for u in nodes:
        if u in assigned:
            continue
        comp = {v for v in nodes if v in reach[u] and u in reach[v]} | {u}
        assigned |= comp
        if len(comp) > 1 or u in edges.get(u, ()):
            cycles.append(sorted(comp))
    return cycles
