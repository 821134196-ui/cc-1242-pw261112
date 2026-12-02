"""Command-line interface for the offline upgrade-bundle planner.

    edgeup check  --manifest bundle.json [--package-dir DIR]
    edgeup plan   --manifest bundle.json [--direction both|upgrade|rollback]
                  [--from-config JSON] [--to-config JSON]
                  [--package-dir DIR] [--out DIR] [--json]
    edgeup verify --manifest bundle.json --plan plan.json [--json]

Exit codes: 0 success, 1 usage/manifest error, 2 blocked by
compatibility windows, 3 blocked by disk/copy limits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .model import Manifest, ManifestError, NEW, OLD
from .planner import ACTIVATE, Plan, diagnose
from .safety import verify_plan

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_COMPAT = 2
EXIT_DISK = 3


def build_parser():
    parser = argparse.ArgumentParser(
        prog="edgeup",
        description="Offline upgrade-bundle planner for edge sites. "
                    "Everything is computed from the local bundle; there is "
                    "no download fallback.",
    )
    parser.add_argument("--version", action="store_true",
                        help="print version and exit")
    sub = parser.add_subparsers(dest="command")

    check = sub.add_parser("check", help="validate a bundle manifest")
    check.add_argument("--manifest", required=True)
    check.add_argument("--package-dir",
                       help="also verify every payload file exists here")
    check.set_defaults(func=_cmd_check)

    plan = sub.add_parser("plan", help="generate upgrade/rollback sequences")
    plan.add_argument("--manifest", required=True)
    plan.add_argument("--direction", choices=("both", "upgrade", "rollback"),
                      default="both")
    plan.add_argument("--from-config",
                      help="JSON object {component: version} to start from "
                           "(default: all-old for upgrade, all-new for rollback)")
    plan.add_argument("--to-config",
                      help="JSON object {component: version} to end at")
    plan.add_argument("--package-dir",
                      help="verify payload files exist here before planning")
    plan.add_argument("--out", help="directory to write <direction>.plan.json")
    plan.add_argument("--json", action="store_true",
                      help="machine-readable output")
    plan.set_defaults(func=_cmd_plan)

    verify = sub.add_parser("verify",
                            help="replay a plan and audit power-loss windows")
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--plan", required=True, help="plan JSON file")
    verify.add_argument("--json", action="store_true")
    verify.set_defaults(func=_cmd_verify)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "version", False):
        from . import __version__
        print(__version__)
        return EXIT_OK
    if not getattr(args, "command", None):
        parser.print_help()
        return EXIT_ERROR
    try:
        return args.func(args)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------

def _cmd_check(args):
    manifest = Manifest.load(args.manifest)
    print(f"bundle: {manifest.package_id}")
    print(f"components ({len(manifest.components)}):")
    for comp in manifest.components:
        print(f"  {comp.name}: {comp.version(OLD)} ({comp.size(OLD)} MB)"
              f" -> {comp.version(NEW)} ({comp.size(NEW)} MB)")
    print(f"compatibility windows ({len(manifest.rules)}):")
    for rule in manifest.rules:
        print(f"  {rule.describe()}")
    print("site limits: "
          f"max unpacked copies = {manifest.max_unpacked_copies or 'unbounded'}, "
          f"disk budget = {manifest.disk_budget_mb or 'unbounded'} MB")

    ok = True
    all_new = (1 << len(manifest.components)) - 1
    if manifest.compatible(all_new):
        print("target (all-new) combination: compatible")
    else:
        print("target (all-new) combination: INCOMPATIBLE")
        for line in manifest.violated(all_new):
            print(f"  {line}")
        ok = False

    if args.package_dir:
        missing = _missing_payloads(manifest, args.package_dir)
        if missing:
            print("payload completeness: MISSING FILES")
            for path in missing:
                print(f"  {path}")
            print("the bundle is incomplete and this tool has no "
                  "download fallback — fix the bundle before going offline")
            ok = False
        else:
            print(f"payload completeness: all {2 * len(manifest.components)} "
                  f"payloads present under {args.package_dir}")
    return EXIT_OK if ok else EXIT_ERROR


def _missing_payloads(manifest, package_dir):
    missing = []
    for comp in manifest.components:
        for side in (OLD, NEW):
            path = os.path.join(package_dir, comp.payload(side))
            if not os.path.isfile(path):
                missing.append(path)
    return missing


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def _cmd_plan(args):
    manifest = Manifest.load(args.manifest)
    if args.package_dir:
        missing = _missing_payloads(manifest, args.package_dir)
        if missing:
            raise ManifestError(
                "bundle incomplete, missing payloads: "
                + ", ".join(missing)
                + " — offline planning has no download fallback"
            )

    directions = ("upgrade", "rollback") if args.direction == "both" \
        else (args.direction,)
    exit_code = EXIT_OK
    emitted = {}
    for direction in directions:
        start_bits, goal_bits = _endpoint_configs(manifest, direction, args)
        result = diagnose(manifest, start_bits, goal_bits, direction=direction)
        if result.kind == "ok":
            emitted[direction] = result.plan.to_dict()
            if args.json:
                continue
            _print_plan(manifest, result.plan)
        else:
            emitted[direction] = result.to_dict()
            if args.json:
                exit_code = EXIT_COMPAT if result.kind == "compatibility" \
                    else EXIT_DISK
                continue
            _print_diagnosis(manifest, result, direction)
            exit_code = EXIT_COMPAT if result.kind == "compatibility" \
                else EXIT_DISK

    if args.json:
        print(json.dumps(emitted, indent=2, ensure_ascii=False))

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        for direction, payload in emitted.items():
            path = os.path.join(args.out, f"{direction}.plan.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
            if not args.json:
                print(f"wrote {path}")
    return exit_code


def _endpoint_configs(manifest, direction, args):
    n = len(manifest.components)
    if direction == "upgrade":
        default_from, default_to = 0, (1 << n) - 1
    elif direction == "rollback":
        default_from, default_to = (1 << n) - 1, 0
    else:
        default_from = default_to = None

    if args.from_config:
        start = manifest.bits_from_config(json.loads(args.from_config))
    elif default_from is not None:
        start = default_from
    else:
        raise ManifestError("--from-config is required for a custom direction")
    if args.to_config:
        goal = manifest.bits_from_config(json.loads(args.to_config))
    elif default_to is not None:
        goal = default_to
    else:
        raise ManifestError("--to-config is required for a custom direction")
    return start, goal


def _print_plan(manifest, plan):
    report = verify_plan(manifest, plan)
    windows = {w.step: w for w in report.windows}
    limits = []
    if manifest.disk_budget_mb is not None:
        limits.append(f"peak disk {plan.peak_disk_mb} MB "
                      f"(budget {manifest.disk_budget_mb} MB)")
    else:
        limits.append(f"peak disk {plan.peak_disk_mb} MB")
    if manifest.max_unpacked_copies is not None:
        limits.append(f"peak copies {plan.peak_copies} "
                      f"(limit {manifest.max_unpacked_copies})")
    else:
        limits.append(f"peak copies {plan.peak_copies}")
    print(f"{plan.direction} plan — {len(plan.steps)} steps · "
          + " · ".join(limits))
    for seq, act in enumerate(plan.steps, 1):
        line = f"  {seq:>2}  {act.describe(manifest)}"
        window = windows.get(seq)
        if window is not None:
            boot = ", ".join(f"{k}={v}" for k, v in window.boot_config.items())
            line += f"   [power-cut safe: reboots into {{{boot}}}]"
        print(line)
    print("  every activation leaves a runnable combination; a power cut "
          "before the following cleanup still reboots into the combination "
          "shown above")


def _print_diagnosis(manifest, result, direction):
    print(f"{direction}: NO FEASIBLE SEQUENCE")
    if result.kind == "disk":
        print("cause: DISK CAPACITY — the compatibility windows admit a "
              "sequence (one exists with limits relaxed); the site's "
              "storage limits block it")
        for line in result.limiting:
            print(f"  {line}")
        return

    print("cause: COMPATIBILITY WINDOWS — no activation order reaches the "
          "target, even with unlimited storage")
    if result.goal_violations:
        print("  the target combination is itself incompatible:")
        for line in result.goal_violations:
            print(f"    {line}")
    if result.reachable is not None and result.total_configs:
        print(f"  reachable combinations from current state: "
              f"{result.reachable} of {result.total_configs}")
    if result.stuck:
        print(f"  stuck components: {', '.join(result.stuck)}")
    if result.blocking:
        print("  blocking constraints:")
        for name, lines in result.blocking.items():
            for line in lines:
                print(f"    {name}: {line}")
    for cycle in result.cycles:
        print("  deadlock cycle: " + " -> ".join(cycle + [cycle[0]]))


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------

def _cmd_verify(args):
    manifest = Manifest.load(args.manifest)
    try:
        with open(args.plan, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"{args.plan}: {exc}") from exc
    plan = Plan.from_dict(manifest, data)
    report = verify_plan(manifest, plan)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return EXIT_OK if report.ok else EXIT_ERROR

    if report.ok:
        print(f"plan replays cleanly: {report.steps_replayed} steps, "
              f"target reached, every intermediate combination runnable, "
              f"all site limits respected")
    else:
        print("plan FAILED verification:")
        for problem in report.problems:
            print(f"  {problem}")

    if report.windows:
        print("crash windows (power loss between activation and old-copy "
              "cleanup):")
        for w in report.windows:
            boot = ", ".join(f"{k}={v}" for k, v in w.boot_config.items())
            status = "runnable" if w.runnable else "NOT RUNNABLE"
            limits = "within limits" if w.within_limits else "OVER LIMITS"
            resume = (f", resume at step {w.resume_step} "
                      f"(cleanup {w.component} {w.retiring_version})"
                      if w.resume_step else "")
            print(f"  after step {w.step} (activate {w.component} "
                  f"{w.activated_version}): reboots into {{{boot}}} — "
                  f"{status}, {w.disk_mb} MB / {w.copies} copies {limits}"
                  f"{resume}")
    return EXIT_OK if report.ok else EXIT_ERROR
