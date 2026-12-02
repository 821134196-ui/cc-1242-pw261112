"""Bundle manifest model: versions, compatibility windows, site limits.

The manifest is the single source of truth for the planner.  For every
component it lists the *old* (currently running) and *new* (target)
version, the disk footprint of each unpacked copy, and the payload
archive shipped inside the bundle.  Cross-component *compatibility
windows* declare which version combinations may run together:

    {"when": {"component": "app", "version": "2.*"},
     "requires": {"runtime": ">=2.0 <3.0"}}

reads as "while app runs any 2.x, runtime must be in [2.0, 3.0)".
"""

from __future__ import annotations

import json
import re
from functools import total_ordering

OLD = 0
NEW = 1
SIDES = (OLD, NEW)
SIDE_NAMES = {OLD: "old", NEW: "new"}


class ManifestError(ValueError):
    """The bundle manifest is invalid, incomplete, or inconsistent."""


@total_ordering
class Version:
    """Dotted numeric version, compared with zero padding (1.4 == 1.4.0)."""

    __slots__ = ("parts",)

    def __init__(self, parts):
        self.parts = tuple(parts)

    @classmethod
    def parse(cls, text):
        if not isinstance(text, str) or not re.fullmatch(r"\d+(\.\d+)*", text.strip()):
            raise ManifestError(f"invalid version string: {text!r}")
        return cls(int(p) for p in text.strip().split("."))

    def _padded(self, width):
        return self.parts + (0,) * (width - len(self.parts))

    def __eq__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        width = max(len(self.parts), len(other.parts))
        return self._padded(width) == other._padded(width)

    def __lt__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        width = max(len(self.parts), len(other.parts))
        return self._padded(width) < other._padded(width)

    def __hash__(self):
        return hash(self.parts)

    def __str__(self):
        return ".".join(str(p) for p in self.parts)

    def __repr__(self):
        return f"Version({self})"


class VersionRange:
    """A conjunction of clauses, e.g. ``>=1.2 <2.0``, ``1.4.*`` or ``*``."""

    __slots__ = ("clauses",)

    _OPERATORS = (">=", "<=", "==", "!=", ">", "<")

    def __init__(self, clauses=()):
        self.clauses = tuple(clauses)

    @classmethod
    def parse(cls, text):
        if text is None:
            return cls()
        text = str(text).strip()
        if text in ("", "*", "any"):
            return cls()
        clauses = []
        for token in re.split(r"[,\s]+", text):
            if not token:
                continue
            if "*" in token:
                clauses.extend(cls._wildcard(token))
                continue
            for op in cls._OPERATORS:
                if token.startswith(op):
                    clauses.append((op, Version.parse(token[len(op):])))
                    break
            else:
                clauses.append(("==", Version.parse(token)))
        return cls(clauses)

    @staticmethod
    def _wildcard(token):
        if not re.fullmatch(r"(\d+\.)*\*", token):
            raise ManifestError(f"invalid wildcard version: {token!r}")
        prefix = [int(p) for p in token.split(".") if p and p != "*"]
        lower = Version(prefix)
        upper = Version(prefix[:-1] + [prefix[-1] + 1])
        return [(">=", lower), ("<", upper)]

    def matches(self, version):
        for op, ref in self.clauses:
            if op == ">=" and not version >= ref:
                return False
            if op == "<=" and not version <= ref:
                return False
            if op == ">" and not version > ref:
                return False
            if op == "<" and not version < ref:
                return False
            if op == "==" and not version == ref:
                return False
            if op == "!=" and not version != ref:
                return False
        return True

    def __str__(self):
        if not self.clauses:
            return "*"
        return " ".join(f"{op}{ref}" for op, ref in self.clauses)


class CompatRule:
    """While ``when_component`` sits inside ``when_range``, every entry of
    ``requires`` must hold for the named dependency's active version."""

    def __init__(self, when_component, when_range, requires, source=None):
        self.when_component = when_component
        self.when_range = when_range or VersionRange()
        self.requires = dict(requires)  # name -> VersionRange
        self.source = source or {}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ManifestError(f"compatibility rule must be an object: {data!r}")
        when = data.get("when") or {}
        if not isinstance(when, dict):
            raise ManifestError(f"'when' must be an object: {data!r}")
        when_component = when.get("component")
        when_range = VersionRange.parse(when.get("version", "*")) if when_component else None
        requires = data.get("requires")
        if not isinstance(requires, dict) or not requires:
            raise ManifestError(f"compatibility rule needs a non-empty 'requires': {data!r}")
        return cls(
            when_component,
            when_range,
            {name: VersionRange.parse(rng) for name, rng in requires.items()},
            data,
        )

    def applies(self, version_of):
        if self.when_component is None:
            return True
        return self.when_range.matches(version_of(self.when_component))

    def describe(self):
        lhs = f"{self.when_component}@{self.when_range}" if self.when_component else "always"
        reqs = ", ".join(f"{name} {rng}" for name, rng in sorted(self.requires.items()))
        return f"{lhs} requires {reqs}"


class Component:
    """One component with its old and new version."""

    def __init__(self, name, versions, sizes, payloads):
        self.name = name
        self.versions = list(versions)    # [old, new] as Version
        self.sizes = list(sizes)          # [old, new] unpacked size in MB
        self.payloads = list(payloads)    # [old, new] archive path inside the bundle

    def version(self, side):
        return self.versions[side]

    def size(self, side):
        return self.sizes[side]

    def payload(self, side):
        return self.payloads[side]

    def side_of_version(self, text):
        wanted = Version.parse(str(text))
        for side in SIDES:
            if self.versions[side] == wanted:
                return side
        raise ManifestError(
            f"component {self.name!r} has no version {text!r} in the bundle "
            f"(only {self.versions[OLD]} and {self.versions[NEW]})"
        )


class Manifest:
    """Parsed bundle manifest plus the site's storage limits."""

    def __init__(self, package_id, components, rules,
                 max_unpacked_copies=None, disk_budget_mb=None):
        self.package_id = package_id
        self.components = list(components)
        self.rules = list(rules)
        self.max_unpacked_copies = max_unpacked_copies
        self.disk_budget_mb = disk_budget_mb
        self.index = {c.name: i for i, c in enumerate(self.components)}

    # -- configuration queries ------------------------------------------

    def version_of(self, name, bits):
        i = self.index[name]
        return self.components[i].version((bits >> i) & 1)

    def config_dict(self, bits):
        return {c.name: str(c.version((bits >> i) & 1))
                for i, c in enumerate(self.components)}

    def bits_from_config(self, config):
        """Map {component: version-string} to an active-version bitmask."""
        if not isinstance(config, dict):
            raise ManifestError(f"configuration must be an object: {config!r}")
        bits = 0
        for i, comp in enumerate(self.components):
            if comp.name not in config:
                raise ManifestError(f"configuration is missing component {comp.name!r}")
            bits |= comp.side_of_version(config[comp.name]) << i
        unknown = set(config) - set(self.index)
        if unknown:
            raise ManifestError(f"unknown components in configuration: {sorted(unknown)}")
        return bits

    def violated_pairs(self, bits):
        """List of (rule, dependency_name) pairs violated by the combination."""
        versions = {c.name: c.version((bits >> i) & 1)
                    for i, c in enumerate(self.components)}
        bad = []
        for rule in self.rules:
            if not rule.applies(versions.get):
                continue
            for dep, rng in rule.requires.items():
                if not rng.matches(versions[dep]):
                    bad.append((rule, dep))
        return bad

    def compatible(self, bits):
        return not self.violated_pairs(bits)

    def violated(self, bits):
        return [
            f"{rule.describe()} — but {dep} is {self.version_of(dep, bits)}"
            for rule, dep in self.violated_pairs(bits)
        ]

    # -- parsing ---------------------------------------------------------

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ManifestError("manifest must be a JSON object")
        raw_components = data.get("components")
        if not isinstance(raw_components, list) or not raw_components:
            raise ManifestError("manifest needs a non-empty 'components' list")

        components = []
        names = set()
        for raw in raw_components:
            comp = cls._parse_component(raw)
            if comp.name in names:
                raise ManifestError(f"duplicate component {comp.name!r}")
            names.add(comp.name)
            components.append(comp)

        rules = [CompatRule.from_dict(r) for r in data.get("compatibility", [])]
        for rule in rules:
            refs = set(rule.requires)
            if rule.when_component:
                refs.add(rule.when_component)
            unknown = refs - names
            if unknown:
                raise ManifestError(
                    f"compatibility rule references unknown components "
                    f"{sorted(unknown)}: {rule.describe()}"
                )

        site = data.get("site") or {}
        max_copies = site.get("max_unpacked_copies")
        budget = site.get("disk_budget_mb")
        if max_copies is not None:
            if not isinstance(max_copies, int) or max_copies < 1:
                raise ManifestError("site.max_unpacked_copies must be a positive integer")
        if budget is not None:
            if not isinstance(budget, (int, float)) or budget < 0:
                raise ManifestError("site.disk_budget_mb must be a non-negative number")
            budget = int(budget)

        manifest = cls(
            data.get("package_id", "bundle"),
            components,
            rules,
            max_unpacked_copies=max_copies,
            disk_budget_mb=budget,
        )

        all_old = 0
        if not manifest.compatible(all_old):
            raise ManifestError(
                "the running (all-old) combination violates the bundle's own "
                "compatibility windows: " + "; ".join(manifest.violated(all_old))
            )
        return manifest

    @staticmethod
    def _parse_component(raw):
        if not isinstance(raw, dict) or not raw.get("name"):
            raise ManifestError(f"component entry needs a 'name': {raw!r}")
        name = raw["name"]
        versions, sizes, payloads = [], [], []
        for side_name in ("old", "new"):
            entry = raw.get(side_name)
            if not isinstance(entry, dict):
                raise ManifestError(f"component {name!r} is missing its {side_name!r} version")
            if "version" not in entry:
                raise ManifestError(f"component {name!r} {side_name}: missing 'version'")
            versions.append(Version.parse(str(entry["version"])))
            size = entry.get("size_mb", 0)
            if not isinstance(size, (int, float)) or size < 0:
                raise ManifestError(f"component {name!r} {side_name}: bad size_mb {size!r}")
            sizes.append(int(size))
            payload = entry.get("payload")
            if not payload or not isinstance(payload, str):
                raise ManifestError(
                    f"component {name!r} {side_name}: missing 'payload' — the bundle "
                    f"must carry every version locally, there is no download fallback"
                )
            payloads.append(payload)
        if versions[OLD] == versions[NEW]:
            raise ManifestError(
                f"component {name!r}: old and new versions are identical ({versions[OLD]})"
            )
        return Component(name, versions, sizes, payloads)

    @classmethod
    def load(cls, path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"{path}: invalid JSON: {exc}") from exc
        except OSError as exc:
            raise ManifestError(f"{path}: {exc}") from exc
        try:
            return cls.from_dict(data)
        except ManifestError as exc:
            raise ManifestError(f"{path}: {exc}") from exc
