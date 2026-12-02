"""Tests for the edgeup offline upgrade planner."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from edgeup.cli import EXIT_COMPAT, EXIT_DISK, EXIT_OK, main
from edgeup.model import Manifest, ManifestError, Version, VersionRange
from edgeup.planner import ACTIVATE, CLEANUP, UNPACK, Plan, diagnose, solve
from edgeup.safety import verify_plan


def make_manifest(site=None, rules=None):
    """The standard two-component bundle used across tests.

    Upgrade must go runtime -> app (app 2.x needs runtime 2.x);
    rollback must go app -> runtime (runtime 1.x needs app 1.x).
    """
    return Manifest.from_dict({
        "package_id": "test-bundle",
        "components": [
            {"name": "runtime",
             "old": {"version": "1.4.2", "size_mb": 100,
                     "payload": "payloads/runtime-1.4.2.tar"},
             "new": {"version": "2.0.0", "size_mb": 150,
                     "payload": "payloads/runtime-2.0.0.tar"}},
            {"name": "app",
             "old": {"version": "1.2.0", "size_mb": 200,
                     "payload": "payloads/app-1.2.0.tar"},
             "new": {"version": "2.1.0", "size_mb": 260,
                     "payload": "payloads/app-2.1.0.tar"}},
        ],
        "compatibility": rules if rules is not None else [
            {"when": {"component": "app", "version": "2.*"},
             "requires": {"runtime": ">=2.0 <3.0"}},
            {"when": {"component": "runtime", "version": "1.*"},
             "requires": {"app": "<2.0"}},
        ],
        "site": site if site is not None
        else {"max_unpacked_copies": 3, "disk_budget_mb": 1000},
    })


def activates(plan):
    return [manifest_name(plan, a) for a in plan.steps if a.op == ACTIVATE]


def manifest_name(plan, action):
    return plan.manifest.components[action.component].name


class VersionTests(unittest.TestCase):
    def test_compare_with_padding(self):
        self.assertEqual(Version.parse("1.4"), Version.parse("1.4.0"))
        self.assertLess(Version.parse("1.9.9"), Version.parse("1.10"))

    def test_range_clauses(self):
        rng = VersionRange.parse(">=1.2 <2.0")
        self.assertTrue(rng.matches(Version.parse("1.4.2")))
        self.assertFalse(rng.matches(Version.parse("2.0.0")))

    def test_wildcard(self):
        rng = VersionRange.parse("2.*")
        self.assertTrue(rng.matches(Version.parse("2.1.0")))
        self.assertFalse(rng.matches(Version.parse("3.0.0")))
        self.assertTrue(VersionRange.parse("*").matches(Version.parse("9.9")))

    def test_bare_version_means_exact(self):
        rng = VersionRange.parse("1.4.2")
        self.assertTrue(rng.matches(Version.parse("1.4.2")))
        self.assertFalse(rng.matches(Version.parse("1.4.3")))


class PlannerTests(unittest.TestCase):
    def test_upgrade_order_respects_windows(self):
        manifest = make_manifest()
        result = diagnose(manifest, 0, 0b11, direction="upgrade")
        self.assertEqual(result.kind, "ok")
        plan = result.plan
        self.assertEqual(len(plan.steps), 6)  # 3 steps per component
        self.assertEqual(activates(plan), ["runtime", "app"])
        self.assertLessEqual(plan.peak_copies, 3)
        self.assertLessEqual(plan.peak_disk_mb, 1000)

    def test_rollback_order_respects_windows(self):
        manifest = make_manifest()
        result = diagnose(manifest, 0b11, 0, direction="rollback")
        self.assertEqual(result.kind, "ok")
        self.assertEqual(activates(result.plan), ["app", "runtime"])

    def test_every_plan_verifies_clean(self):
        manifest = make_manifest()
        for start, goal in ((0, 0b11), (0b11, 0)):
            plan = solve(manifest, start, goal,
                         max_mb=manifest.disk_budget_mb,
                         max_copies=manifest.max_unpacked_copies)
            report = verify_plan(manifest, plan)
            self.assertTrue(report.ok, report.problems)
            self.assertTrue(report.reached_target)

    def test_crash_windows_are_runnable(self):
        """Power loss between activation and cleanup reboots runnable."""
        manifest = make_manifest()
        plan = solve(manifest, 0, 0b11, max_mb=1000, max_copies=3)
        report = verify_plan(manifest, plan)
        self.assertEqual(len(report.windows), 2)
        for window in report.windows:
            self.assertTrue(window.runnable)
            self.assertTrue(window.within_limits)
            self.assertIsNotNone(window.resume_step)
            self.assertGreater(window.resume_step, window.step)

    def test_copy_limit_diagnosis(self):
        # 2 components, only 2 unpacked copies allowed: no staging slot.
        manifest = make_manifest(site={"max_unpacked_copies": 2})
        result = diagnose(manifest, 0, 0b11)
        self.assertEqual(result.kind, "disk")
        self.assertEqual(result.min_copies, 3)
        self.assertTrue(any("copy" in line for line in result.limiting))

    def test_disk_budget_diagnosis(self):
        # Start uses 300 MB; peak needs 300 - 100 + 150 + 260 = 610 MB.
        manifest = make_manifest(site={"disk_budget_mb": 600})
        result = diagnose(manifest, 0, 0b11)
        self.assertEqual(result.kind, "disk")
        self.assertEqual(result.min_disk_mb, 610)
        self.assertTrue(any("610" in line for line in result.limiting))

    def test_compat_deadlock_diagnosis(self):
        # Each new version requires the other's new version first.
        manifest = make_manifest(rules=[
            {"when": {"component": "app", "version": "2.*"},
             "requires": {"runtime": ">=2.0"}},
            {"when": {"component": "runtime", "version": "2.*"},
             "requires": {"app": ">=2.0"}},
        ])
        result = diagnose(manifest, 0, 0b11)
        self.assertEqual(result.kind, "compatibility")
        self.assertEqual(sorted(result.stuck), ["app", "runtime"])
        self.assertIn("app", result.blocking)
        self.assertIn("runtime", result.blocking)
        self.assertEqual([sorted(c) for c in result.cycles],
                         [["app", "runtime"]])
        self.assertEqual(result.reachable, 1)  # only the all-old state

    def test_goal_combination_incompatible(self):
        manifest = make_manifest(rules=[
            {"when": {"component": "app", "version": "2.*"},
             "requires": {"runtime": "<2.0"}},
        ])
        result = diagnose(manifest, 0, 0b11)
        self.assertEqual(result.kind, "compatibility")
        self.assertTrue(result.goal_violations)

    def test_single_component(self):
        manifest = Manifest.from_dict({
            "components": [
                {"name": "agent",
                 "old": {"version": "0.9.1", "size_mb": 80, "payload": "p/a-old"},
                 "new": {"version": "1.1.0", "size_mb": 120, "payload": "p/a-new"}},
            ],
            "site": {"max_unpacked_copies": 2, "disk_budget_mb": 200},
        })
        plan = solve(manifest, 0, 1, max_mb=200, max_copies=2)
        self.assertIsNotNone(plan)
        self.assertEqual([a.op for a in plan.steps], [UNPACK, ACTIVATE, CLEANUP])

    def test_resume_from_mid_upgrade_state(self):
        """After a crash the operator can replan from the current config."""
        manifest = make_manifest()
        # runtime already switched, app still old (the crash-window state,
        # minus the already-cleaned runtime old copy).
        start = manifest.bits_from_config({"runtime": "2.0.0", "app": "1.2.0"})
        plan = solve(manifest, start, 0b11, max_mb=1000, max_copies=3)
        self.assertIsNotNone(plan)
        self.assertEqual(activates(plan), ["app"])

    def test_no_site_limits(self):
        manifest = make_manifest(site={})
        plan = solve(manifest, 0, 0b11)
        self.assertIsNotNone(plan)

    def test_start_config_incompatible_raises(self):
        manifest = make_manifest()
        with self.assertRaises(ManifestError):
            solve(manifest, 0b10, 0b11)  # app new + runtime old violates window

    def test_running_all_old_must_be_compatible(self):
        with self.assertRaises(ManifestError):
            make_manifest(rules=[
                {"when": {"component": "app", "version": "1.*"},
                 "requires": {"runtime": ">=9.0"}},
            ])


class ManifestTests(unittest.TestCase):
    def test_payload_required(self):
        with self.assertRaises(ManifestError) as ctx:
            Manifest.from_dict({
                "components": [
                    {"name": "a",
                     "old": {"version": "1.0", "size_mb": 1},
                     "new": {"version": "2.0", "size_mb": 1,
                             "payload": "p"}},
                ],
            })
        self.assertIn("payload", str(ctx.exception))

    def test_identical_versions_rejected(self):
        with self.assertRaises(ManifestError):
            Manifest.from_dict({
                "components": [
                    {"name": "a",
                     "old": {"version": "1.0", "size_mb": 1, "payload": "p"},
                     "new": {"version": "1.0", "size_mb": 1, "payload": "p"}},
                ],
            })

    def test_unknown_rule_reference_rejected(self):
        with self.assertRaises(ManifestError):
            make_manifest(rules=[
                {"when": {"component": "ghost"}, "requires": {"app": "*"}},
            ])


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.manifest_path = os.path.join(self.tmp.name, "bundle.json")
        manifest = make_manifest()
        with open(self.manifest_path, "w", encoding="utf-8") as fh:
            json.dump(_manifest_dict(manifest), fh)

    def run_cli(self, argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(argv)
        return code, out.getvalue()

    def test_plan_both_directions(self):
        code, out = self.run_cli(
            ["plan", "--manifest", self.manifest_path])
        self.assertEqual(code, EXIT_OK)
        self.assertIn("upgrade plan", out)
        self.assertIn("rollback plan", out)
        self.assertIn("power-cut safe", out)

    def test_plan_writes_files_and_verify_passes(self):
        outdir = os.path.join(self.tmp.name, "plans")
        code, _ = self.run_cli(
            ["plan", "--manifest", self.manifest_path, "--out", outdir])
        self.assertEqual(code, EXIT_OK)
        for direction in ("upgrade", "rollback"):
            plan_path = os.path.join(outdir, f"{direction}.plan.json")
            self.assertTrue(os.path.isfile(plan_path))
            code, out = self.run_cli(
                ["verify", "--manifest", self.manifest_path,
                 "--plan", plan_path])
            self.assertEqual(code, EXIT_OK, out)
            self.assertIn("replays cleanly", out)
            self.assertIn("crash windows", out)

    def test_disk_blocked_exit_code(self):
        manifest = make_manifest(site={"max_unpacked_copies": 2})
        with open(self.manifest_path, "w", encoding="utf-8") as fh:
            json.dump(_manifest_dict(manifest), fh)
        code, out = self.run_cli(
            ["plan", "--manifest", self.manifest_path,
             "--direction", "upgrade"])
        self.assertEqual(code, EXIT_DISK)
        self.assertIn("DISK CAPACITY", out)

    def test_compat_blocked_exit_code(self):
        manifest = make_manifest(rules=[
            {"when": {"component": "app", "version": "2.*"},
             "requires": {"runtime": ">=2.0"}},
            {"when": {"component": "runtime", "version": "2.*"},
             "requires": {"app": ">=2.0"}},
        ])
        with open(self.manifest_path, "w", encoding="utf-8") as fh:
            json.dump(_manifest_dict(manifest), fh)
        code, out = self.run_cli(
            ["plan", "--manifest", self.manifest_path,
             "--direction", "upgrade"])
        self.assertEqual(code, EXIT_COMPAT)
        self.assertIn("COMPATIBILITY", out)
        self.assertIn("deadlock cycle", out)

    def test_check_with_payloads(self):
        pkg = os.path.join(self.tmp.name, "pkg")
        manifest = make_manifest()
        for comp in manifest.components:
            for side in (0, 1):
                path = os.path.join(pkg, comp.payload(side))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as fh:
                    fh.write("payload")
        code, out = self.run_cli(
            ["check", "--manifest", self.manifest_path, "--package-dir", pkg])
        self.assertEqual(code, EXIT_OK, out)
        self.assertIn("all 4 payloads present", out)

    def test_check_missing_payloads(self):
        pkg = os.path.join(self.tmp.name, "pkg")
        os.makedirs(pkg)
        code, out = self.run_cli(
            ["check", "--manifest", self.manifest_path, "--package-dir", pkg])
        self.assertEqual(code, 1)
        self.assertIn("MISSING", out)
        self.assertIn("no download fallback", out.replace("\n", " "))

    def test_plan_json_output(self):
        code, out = self.run_cli(
            ["plan", "--manifest", self.manifest_path, "--json"])
        self.assertEqual(code, EXIT_OK)
        data = json.loads(out)
        self.assertIn("upgrade", data)
        self.assertEqual(len(data["upgrade"]["steps"]), 6)


def _manifest_dict(manifest):
    """Rebuild a manifest dict from a parsed Manifest (for file fixtures)."""
    return {
        "package_id": manifest.package_id,
        "components": [
            {"name": c.name,
             "old": {"version": str(c.version(0)), "size_mb": c.size(0),
                     "payload": c.payload(0)},
             "new": {"version": str(c.version(1)), "size_mb": c.size(1),
                     "payload": c.payload(1)}}
            for c in manifest.components
        ],
        "compatibility": [r.source for r in manifest.rules],
        "site": {k: v for k, v in (
            ("max_unpacked_copies", manifest.max_unpacked_copies),
            ("disk_budget_mb", manifest.disk_budget_mb)) if v is not None},
    }


if __name__ == "__main__":
    unittest.main()
