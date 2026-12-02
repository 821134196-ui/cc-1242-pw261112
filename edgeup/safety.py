"""Plan verification and power-loss crash-window analysis.

The planner guarantees its invariants by construction; this module
*replays* a plan step by step and proves them independently, so a plan
file handed to a site can be checked before it is trusted.

The critical window is the one the operator asked about: power lost
*after* a dependency switch (``activate``) and *before* the old copy is
cleaned up.  At that instant both copies occupy disk and the boot
configuration is the new active combination — which the plan only
entered because it satisfies every compatibility window.  For each such
window the verifier records exactly what the site would reboot into and
at which step the plan resumes.
"""

from __future__ import annotations

from .planner import ACTIVATE, CLEANUP, UNPACK


class CrashWindow:
    """State the site is in if power fails right after an activation."""

    def __init__(self, step, component, activated_version, retiring_version,
                 boot_config, runnable, disk_mb, copies, within_limits,
                 resume_step):
        self.step = step
        self.component = component
        self.activated_version = activated_version
        self.retiring_version = retiring_version
        self.boot_config = boot_config
        self.runnable = runnable
        self.disk_mb = disk_mb
        self.copies = copies
        self.within_limits = within_limits
        self.resume_step = resume_step

    def to_dict(self):
        return dict(self.__dict__)


class VerifyReport:
    def __init__(self):
        self.problems = []
        self.windows = []
        self.steps_replayed = 0
        self.reached_target = False

    @property
    def ok(self):
        return not self.problems

    def to_dict(self):
        return {
            "ok": self.ok,
            "problems": self.problems,
            "windows": [w.to_dict() for w in self.windows],
            "steps_replayed": self.steps_replayed,
            "reached_target": self.reached_target,
        }


def verify_plan(manifest, plan):
    """Replay ``plan`` against ``manifest`` and check every invariant.

    Checked after *every* step: the active combination satisfies all
    compatibility windows, every active copy is actually on disk, and the
    site's copy-count / disk budgets hold.  Additionally, for each
    activation a :class:`CrashWindow` is recorded describing the reboot
    state for a power cut between activation and old-copy cleanup.
    """
    report = VerifyReport()
    n = len(manifest.components)
    bits = plan.start_bits
    unpacked = {(i, (bits >> i) & 1) for i in range(n)}
    sizes = {(i, s): comp.size(s)
             for i, comp in enumerate(manifest.components) for s in (0, 1)}

    def usage():
        return sum(sizes[key] for key in unpacked)

    if not manifest.compatible(bits):
        report.problems.append(
            "start configuration violates compatibility windows: "
            + "; ".join(manifest.violated(bits))
        )

    for seq, act in enumerate(plan.steps, 1):
        comp = manifest.components[act.component]
        version = str(comp.version(act.side))
        if act.op == UNPACK:
            if (act.component, act.side) in unpacked:
                report.problems.append(
                    f"step {seq}: {comp.name} {version} is already unpacked")
            unpacked.add((act.component, act.side))
        elif act.op == ACTIVATE:
            if (act.component, act.side) not in unpacked:
                report.problems.append(
                    f"step {seq}: cannot activate {comp.name} {version} — "
                    f"copy not unpacked")
            bits = (bits & ~(1 << act.component)) | (act.side << act.component)
        elif act.op == CLEANUP:
            if (act.component, act.side) not in unpacked:
                report.problems.append(
                    f"step {seq}: cannot clean up {comp.name} {version} — "
                    f"copy not on disk")
            if (bits >> act.component) & 1 == act.side:
                report.problems.append(
                    f"step {seq}: cannot clean up {comp.name} {version} — "
                    f"it is the running copy")
            unpacked.discard((act.component, act.side))
        else:
            report.problems.append(f"step {seq}: unknown op {act.op!r}")

        # Invariants that must hold at every instant, crash or not.
        active_keys = {(i, (bits >> i) & 1) for i in range(n)}
        if not active_keys <= unpacked:
            report.problems.append(
                f"step {seq}: an active copy is missing from disk")
        runnable = manifest.compatible(bits)
        if not runnable:
            report.problems.append(
                f"step {seq}: active combination violates windows: "
                + "; ".join(manifest.violated(bits)))
        within = True
        if manifest.max_unpacked_copies is not None \
                and len(unpacked) > manifest.max_unpacked_copies:
            report.problems.append(
                f"step {seq}: {len(unpacked)} unpacked copies exceed limit "
                f"{manifest.max_unpacked_copies}")
            within = False
        if manifest.disk_budget_mb is not None \
                and usage() > manifest.disk_budget_mb:
            report.problems.append(
                f"step {seq}: {usage()} MB unpacked exceeds budget "
                f"{manifest.disk_budget_mb} MB")
            within = False

        if act.op == ACTIVATE:
            other = act.side ^ 1
            resume = next(
                (later for later, nxt in enumerate(plan.steps, 1)
                 if later > seq and nxt.op == CLEANUP
                 and nxt.component == act.component and nxt.side == other),
                None,
            )
            report.windows.append(CrashWindow(
                step=seq,
                component=comp.name,
                activated_version=version,
                retiring_version=str(comp.version(other)),
                boot_config=manifest.config_dict(bits),
                runnable=runnable,
                disk_mb=usage(),
                copies=len(unpacked),
                within_limits=within,
                resume_step=resume,
            ))

    report.steps_replayed = len(plan.steps)
    goal_unpacked = {(i, (plan.goal_bits >> i) & 1) for i in range(n)}
    report.reached_target = bits == plan.goal_bits and unpacked == goal_unpacked
    if not report.reached_target:
        report.problems.append("plan does not reach its target state")
    return report
