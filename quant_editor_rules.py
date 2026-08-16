"""Dependency-free parser and deterministic compiler for Quant Editor rules."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import random
import re
from typing import Any, Iterable, Mapping

from .quantize_krea2 import _QUANT_SUFFIXES, is_target, leaf_name

METHODS = ("native", "feedback", "svd_feedback")
GROUPS = (32, 64, 128, 256, 512, 1024)


class RuleError(ValueError):
    pass


@dataclass(frozen=True)
class Region:
    o: tuple[int | None, int | None] = (None, None)
    i: tuple[int | None, int | None] = (None, None)

    def key(self) -> str:
        return "o={}:{};i={}:{}".format(*self.o, *self.i)


@dataclass(frozen=True)
class Selector:
    text: str
    block: str
    family: str | None = None
    projection: str | None = None
    region: Region = Region()


@dataclass
class Rule:
    selector: Selector
    strength: Any = None
    params: dict[str, Any] = field(default_factory=dict)
    line: int = 0


@dataclass(frozen=True)
class ResolvedEdit:
    target: str
    region: Region
    strength: float | str
    method: str
    rank: int
    group: int
    iters: int
    order: int = 0


def _outside_colon(s: str) -> int:
    depth = 0
    for n, ch in enumerate(s):
        depth += ch == "["
        depth -= ch == "]"
        if ch == ":" and depth == 0:
            return n
    return -1


def _number(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise RuleError("invalid number {!r}".format(value)) from exc
    if not math.isfinite(result):
        raise RuleError("numbers must be finite")
    return result


def _choice(value: str, *, numeric=False):
    if "|" in value:
        vals = value.split("|")
        if any(not x for x in vals):
            raise RuleError("malformed choice {!r}".format(value))
        return tuple(int(x) for x in vals) if numeric else tuple(vals)
    return int(value) if numeric else value


def _parse_region(value: str | None) -> Region:
    if not value:
        return Region()
    axes = {}
    for item in value.split(","):
        match = re.fullmatch(r"([oi])=(\d+)(?::(\d+))?", item.strip())
        if not match or match.group(1) in axes:
            raise RuleError("invalid region {!r}".format(value))
        start, stop = int(match.group(2)), match.group(3)
        stop = int(stop) if stop is not None else start + 1
        if stop <= start:
            raise RuleError("region ranges must be non-empty and increasing")
        axes[match.group(1)] = (start, stop)
    return Region(axes.get("o", (None, None)), axes.get("i", (None, None)))


def _parse_selector(text: str) -> Selector:
    match = re.fullmatch(r"([^\[]+)(?:\[([^\]]+)\])?", text.strip())
    if not match:
        raise RuleError("malformed selector {!r}".format(text))
    bits = match.group(1).split(".")
    if len(bits) > 3:
        raise RuleError("unknown projection in {!r}".format(text))
    block = bits[0]
    if not (block == "*" or re.fullmatch(r"\d+(?:-\d+)?", block)):
        raise RuleError("invalid block selector {!r}".format(block))
    if "-" in block:
        a, b = map(int, block.split("-"))
        if b < a:
            raise RuleError("block range is reversed")
    family = bits[1] if len(bits) > 1 else None
    projection = bits[2] if len(bits) > 2 else None
    if family not in (None, "attn", "mlp"):
        raise RuleError("unknown module family {!r}".format(family))
    if projection and "{}.{}".format(family, projection) not in _QUANT_SUFFIXES:
        raise RuleError("unknown projection {!r}".format(projection))
    return Selector(text.strip(), block, family, projection, _parse_region(match.group(2)))


def parse_rules(text: str) -> list[Rule]:
    rules = []
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        pos = _outside_colon(line)
        selector_text, rest = (line, "") if pos < 0 else (line[:pos], line[pos + 1:])
        chunks = [x.strip() for x in rest.split(";")] if pos >= 0 else []
        strength = None
        if chunks:
            value = chunks.pop(0)
            if value == "base": strength = "base"
            elif ".." in value:
                pair = value.split("..")
                if len(pair) != 2: raise RuleError("line {}: malformed range".format(line_no))
                strength = (_number(pair[0]), _number(pair[1]))
                if strength[0] > strength[1]: raise RuleError("line {}: random range reversed".format(line_no))
            elif value: strength = _number(value)
        params = {}
        for chunk in chunks:
            if "=" not in chunk: raise RuleError("line {}: expected parameter=value".format(line_no))
            key, value = map(str.strip, chunk.split("=", 1))
            if key not in ("method", "rank", "group", "iters") or key in params:
                raise RuleError("line {}: unsupported/duplicate parameter {!r}".format(line_no, key))
            params[key] = _choice(value, numeric=key != "method")
        rules.append(Rule(_parse_selector(selector_text), strength, params, line_no))
    if not rules:
        raise RuleError("no rules supplied")
    return rules


def _spec(model_spec):
    if hasattr(model_spec, "targets"):
        targets = model_spec.targets
        shapes = getattr(model_spec, "shapes", {})
        prefix = getattr(model_spec, "prefix", "")
    elif isinstance(model_spec, Mapping):
        targets = model_spec.get("targets", model_spec.keys())
        shapes = model_spec.get("shapes", {})
        prefix = model_spec.get("prefix", "")
    else:
        targets, shapes, prefix = model_spec, {}, ""
    return sorted(str(x) for x in targets), shapes, prefix


def expand_selector(selector: Selector, model_spec) -> list[str]:
    targets, _, prefix = _spec(model_spec)
    if selector.block == "*": blocks = None
    elif "-" in selector.block:
        a, b = map(int, selector.block.split("-")); blocks = set(range(a, b + 1))
    else: blocks = {int(selector.block)}
    found = []
    for target in targets:
        layer = target[:-7] if target.endswith(".weight") else target
        if not is_target(layer, prefix): continue
        rest = layer[len(prefix + "blocks."):]
        block_text, _ = rest.split(".", 1)
        leaf = leaf_name(layer, prefix)
        if blocks is not None and int(block_text) not in blocks: continue
        if selector.family and not leaf.startswith(selector.family + "."): continue
        if selector.projection and leaf != selector.family + "." + selector.projection: continue
        found.append(layer)
    if not found:
        raise RuleError("selector {!r} matched no target tensors".format(selector.text))
    return found


def _stable(seed, target, parameter, region):
    raw = "{}\0{}\0{}\0{}".format(seed, target, parameter, region.key()).encode()
    return random.Random(int.from_bytes(hashlib.sha256(raw).digest()[:8], "big"))


def _resolve(value, seed, target, parameter, region):
    rng = _stable(seed, target, parameter, region)
    if isinstance(value, tuple):
        if len(value) == 2 and all(isinstance(x, float) for x in value): return rng.uniform(*value)
        return value[rng.randrange(len(value))]
    return value


def _validate_region(region, shape, target):
    if shape is None: return
    if len(shape) != 2: raise RuleError("{} is not a matrix".format(target))
    for axis, bounds, size in (("o", region.o, shape[0]), ("i", region.i, shape[1])):
        if bounds[0] is not None and bounds[1] > size:
            raise RuleError("{} region {}={}..{} exceeds dimension {}".format(target, axis, *bounds, size))


def resolve_rules(parsed_rules, seed: int, defaults: Mapping[str, Any], model_spec=None):
    model_spec = model_spec if model_spec is not None else defaults.get("model_spec")
    if model_spec is None: raise RuleError("model_spec is required")
    _, shapes, _ = _spec(model_spec)
    out = []
    for order, rule in enumerate(parsed_rules):
        for target in expand_selector(rule.selector, model_spec):
            shape = shapes.get(target) or shapes.get(target + ".weight")
            _validate_region(rule.selector.region, shape, target)
            strength = rule.strength
            if strength is None: strength = (float(defaults["default_min"]), float(defaults["default_max"]))
            strength = _resolve(strength, seed, target, "strength", rule.selector.region)
            vals = {}
            for key, default_key in (("method", "default_method"), ("rank", "default_rank"),
                                     ("group", "default_groupsize"), ("iters", "default_iterations")):
                vals[key] = _resolve(rule.params.get(key, defaults[default_key]), seed, target, key, rule.selector.region)
            if vals["method"] not in METHODS: raise RuleError("unsupported method {!r}".format(vals["method"]))
            if int(vals["group"]) not in GROUPS: raise RuleError("unsupported group size {}".format(vals["group"]))
            if int(vals["rank"]) <= 0 or int(vals["iters"]) < 1: raise RuleError("rank and iterations must be positive")
            out.append(ResolvedEdit(target, rule.selector.region, strength, vals["method"],
                                    int(vals["rank"]), int(vals["group"]), int(vals["iters"]), order))
    return out


def compile_edit_plan(resolved_rules: Iterable[ResolvedEdit]):
    """Group edits by tensor. Order is retained; consumers apply later rectangles last."""
    plan = {}
    for edit in resolved_rules:
        plan.setdefault(edit.target, []).append(edit)
    return {key: tuple(value) for key, value in sorted(plan.items())}


def _region_text(region):
    parts = []
    for axis, (start, stop) in (("o", region.o), ("i", region.i)):
        if start is not None: parts.append("{}={}".format(axis, start) if stop == start + 1 else "{}={}:{}".format(axis, start, stop))
    return "[{}]".format(",".join(parts)) if parts else ""


def serialize_resolved_rules(plan, seed=None, session_revision=0):
    lines = ["# Krea2 Quant Editor resolved rules"]
    if seed is not None: lines.append("# seed={}".format(seed))
    lines += ["# session_revision={}".format(session_revision), ""]
    edits = [e for values in plan.values() for e in values]
    for e in sorted(edits, key=lambda x: (x.order, x.target, x.region.key())):
        short = re.sub(r"^.*?blocks\.", "", e.target)
        # 17 significant digits round-trips every binary64 value exactly.
        strength = "base" if e.strength == "base" else "{:.17g}".format(e.strength)
        lines.append("{}{}:{};method={};rank={};group={};iters={}".format(
            short, _region_text(e.region), strength, e.method, e.rank, e.group, e.iters))
    return "\n".join(lines) + "\n"


def preview_plan(plan) -> str:
    edits = [e for values in plan.values() for e in values]
    methods = {m: sum(e.method == m for e in edits) for m in METHODS}
    return "Rules valid.\n\nMatched tensors: {}\nSub-regions: {}\n\nMethods:\n{}\n\nEstimated BF16 source reads: {} tensors".format(
        len(plan), sum(e.region != Region() for e in edits),
        "\n".join("{}: {}".format(k, v) for k, v in methods.items()), len(plan))
