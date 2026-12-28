"""Legal shape variants for cudaLLM tasks, and the backend that measures on them.

A task ships one ``get_inputs()`` and no shape contract. We take the tensors it
returns, move one axis, and keep the move only if the trusted reference still
runs. Constructor arguments never change, so an axis fixed by a parameter such as
``in_features`` rejects itself.

Six points per task: ``s0`` as shipped, ``s0_reseed`` (same shape, new values),
``half``, ``plus1``, ``minus1`` and ``plus17`` on the moved axis.

    python3 -m experiments.edit_credit.cudallm_points reference.py contract.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.edit_credit.io_util import write_json  # noqa: E402
from experiments.edit_credit.measure_edits import TorchBackend  # noqa: E402
from experiments.edit_credit.score_edits import FAIL, PASS, UNKNOWN  # noqa: E402
from experiments.verification_budget import p2_measure  # noqa: E402

SEED = 20261225
SHAPE_POINTS = ("half", "plus1", "minus1", "plus17")
POINTS = ("s0", "s0_reseed", *SHAPE_POINTS)
MODES = ("eval", "train")  # KernelGYM evaluates in eval mode
MIN_AXIS = 8
MAX_ELEMENTS = 2**28
MAX_SUBSETS = 64
RTOL = 2**-13
ATOL_STRICT = 1e-5
ATOL_LENIENT = 1e-3
DISTINCT_SAMPLE = 1 << 20


def map_tensors(fn, tree):
    import torch

    if torch.is_tensor(tree):
        return fn(tree)
    if isinstance(tree, (list, tuple)):
        items = [map_tensors(fn, item) for item in tree]
        return type(tree)(*items) if hasattr(tree, "_fields") else type(tree)(items)
    if isinstance(tree, dict):
        return {key: map_tensors(fn, value) for key, value in tree.items()}
    return tree


def tensor_leaves(tree) -> list:
    found = []
    map_tensors(found.append, tree)
    return found


def resample(tensor, shape, generator):
    """New values with the same dtype, range and rough distribution.

    Repeating the old values would hide a kernel that wraps its index at the
    tail, so every element is drawn again. Continuous inputs stay free of ties;
    otherwise argmax-like outputs would differ for no reason.
    """
    import torch

    shape = tuple(shape)
    if tensor.numel() <= 1:
        return tensor.clone()
    flat = tensor.detach().reshape(-1)
    count = 1
    for dim in shape:
        count *= dim
    if tensor.dim() == 1 and not tensor.is_floating_point() and tensor.dtype != torch.bool:
        order = torch.arange(flat.numel(), dtype=flat.dtype)
        if torch.equal(flat, order):
            return torch.arange(count, dtype=flat.dtype)
        if torch.equal(flat.sort().values, order):
            return torch.randperm(count, generator=generator).to(flat.dtype)
    pool = flat
    if flat.numel() > DISTINCT_SAMPLE:
        pool = flat[torch.randint(flat.numel(), (DISTINCT_SAMPLE,), generator=generator)]
    if tensor.is_floating_point() and torch.unique(pool).numel() > 0.5 * pool.numel():
        ordered = pool.sort().values
        left = torch.randint(ordered.numel() - 1, (count,), generator=generator)
        weight = torch.rand(count, generator=generator, dtype=torch.float64).to(flat.dtype)
        values = ordered[left] + (ordered[left + 1] - ordered[left]) * weight
        if tensor.dim() == 1 and bool((flat[1:] >= flat[:-1]).all()):
            values = values.sort().values
    else:
        values = pool[torch.randint(pool.numel(), (count,), generator=generator)]
    return values.reshape(shape)


def materialize(module, point: dict):
    """Build the CPU inputs of one point. Same point, same values."""
    import torch

    torch.manual_seed(int(point["seed"]))
    inputs = module.get_inputs()
    if not point["resample"]:
        return inputs
    generator = torch.Generator().manual_seed(int(point["seed"]))
    move = {tuple(item) for item in point["move"]}
    counter = itertools.count()

    def redraw(tensor):
        index = next(counter)
        shape = [point["size"] if (index, axis) in move else dim for axis, dim in enumerate(tensor.shape)]
        return resample(tensor, shape, generator)

    return map_tensors(redraw, inputs)


def init_args(module) -> list:
    return list(module.get_init_inputs()) if hasattr(module, "get_init_inputs") else []


def build_model(module, class_name: str, args: list, device: str, mode: str):
    import torch

    torch.manual_seed(0)
    ctor = getattr(module, class_name)
    try:
        model = ctor(*args)
    except TypeError:
        model = ctor()
    return model.to(device).train(mode == "train")


def forward(model, inputs, seed: int) -> list:
    """Clone the inputs first: references with inplace ops overwrite them."""
    import torch

    torch.manual_seed(seed)
    with torch.no_grad():
        return tensor_leaves(model(*map_tensors(lambda tensor: tensor.clone(), inputs)))


def all_finite(outputs: list) -> bool:
    import torch

    return all(bool(torch.isfinite(item).all()) for item in outputs if item.is_floating_point())


def compare(actual: list, expected: list) -> dict:
    import torch

    shapes = [list(item.shape) for item in actual], [list(item.shape) for item in expected]
    if shapes[0] != shapes[1]:
        return {"lenient": False, "strict": False, "error": f"output shape {shapes[0]} != {shapes[1]}"}
    lenient = strict = True
    worst = 0.0
    for left, right in zip(actual, expected):
        if not right.is_floating_point():
            same = bool(torch.equal(left.to(right.dtype), right))
            lenient, strict = lenient and same, strict and same
            continue
        left = left.to(right.dtype)
        if not bool(torch.isfinite(left).all()):
            return {"lenient": False, "strict": False, "error": "non-finite output"}
        if right.numel():
            worst = max(worst, float((left - right).abs().max()))
        lenient = lenient and bool(torch.allclose(left, right, rtol=RTOL, atol=ATOL_LENIENT))
        strict = strict and bool(torch.allclose(left, right, rtol=RTOL, atol=ATOL_STRICT))
    return {"lenient": lenient, "strict": strict, "max_error": worst}


def candidate_moves(inputs) -> list[dict]:
    """Axes to try, innermost first.

    All axes that share a size move together when that is legal, so a kernel is
    never blamed for trusting an equality the task may have intended.
    """
    where: dict[int, list[tuple[int, int, int]]] = {}
    for index, tensor in enumerate(tensor_leaves(inputs)):
        for axis, dim in enumerate(tensor.shape):
            if dim >= MIN_AXIS and dim % 2 == 0:
                where.setdefault(int(dim), []).append((index, axis, tensor.dim() - 1 - axis))
    moves = []
    for size, spots in sorted(where.items(), key=lambda item: (min(spot[2] for spot in item[1]), -item[0])):
        subsets = [
            subset
            for count in range(len(spots), 0, -1)
            for subset in sorted(itertools.combinations(spots, count), key=lambda s: max(spot[2] for spot in s))
        ]
        for subset in subsets[:MAX_SUBSETS]:
            moves.append({
                "size": size,
                "move": [[index, axis] for index, axis, _ in subset],
                "breaks_equality": len(subset) < len(spots),
            })
    return moves


def _point(name: str, seed: int, inputs, outputs: list, **extra) -> dict:
    return {
        "input_id": name,
        "seed": seed,
        "resample": name != "s0",
        **extra,
        "tensors": [{"shape": list(tensor.shape)} for tensor in tensor_leaves(inputs)],
        "expected_output": {"shape": [sum(tensor.numel() for tensor in outputs)]},
    }


def build_contract(reference: Path) -> dict:
    """Run the reference on CPU and return the six points, or why there are none."""
    import torch

    module = p2_measure._load_module(reference, "cudallm_reference")
    args = init_args(module)
    torch.manual_seed(SEED)
    shipped = module.get_inputs()
    if not tensor_leaves(shipped):
        return {"ok": False, "reason": "no_tensor_input"}
    if sum(tensor.numel() for tensor in tensor_leaves(shipped)) > MAX_ELEMENTS:
        return {"ok": False, "reason": "too_large"}

    modes = []
    for mode in MODES:
        first = forward(build_model(module, "Model", args, "cpu", mode), shipped, 1)
        second = forward(build_model(module, "Model", args, "cpu", mode), shipped, 2)
        if first and all_finite(first) and all(torch.equal(a, b) for a, b in zip(first, second)):
            modes.append(mode)
    if not modes:
        return {"ok": False, "reason": "s0_not_finite_or_not_deterministic"}
    model = build_model(module, "Model", args, "cpu", modes[0])
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    def attempt(name: str, move: list, size: int):
        point = {"seed": SEED + POINTS.index(name), "resample": name != "s0", "move": move, "size": size}
        try:
            inputs = materialize(module, point)
            model.load_state_dict(state)
            outputs = forward(model, inputs, 0)
        except Exception:  # noqa: BLE001
            return None
        if not all_finite(outputs):
            return None
        return _point(name, point["seed"], inputs, outputs, move=move, size=size), [list(o.shape) for o in outputs]

    reseed = attempt("s0_reseed", [], 0)
    if reseed is None:
        return {"ok": False, "reason": "reference_rejects_new_values"}
    for option in candidate_moves(shipped):
        size = option["size"]
        sizes = {"plus1": size + 1, "minus1": size - 1, "plus17": size + 17, "half": size // 2}
        built = {}
        for name, value in sizes.items():
            built[name] = attempt(name, option["move"], value)
            if built[name] is None:
                break
        if any(value is None for value in built.values()):
            continue
        # Every output dimension must follow the axis linearly. This drops
        # accidental broadcasts and window-style ops with rounded lengths.
        dims = {name: [d for shape in value[1] for d in shape] for name, value in {**built, "s0": reseed}.items()}
        ranks = {name: [len(shape) for shape in value[1]] for name, value in {**built, "s0": reseed}.items()}
        if len({tuple(rank) for rank in ranks.values()}) != 1:
            continue
        if any(
            up - mid != mid - down or far - mid != 17 * (up - mid) or 2 * (mid - low) != size * (up - mid)
            for up, mid, down, far, low in zip(*(dims[name] for name in ("plus1", "s0", "minus1", "plus17", "half")))
        ):
            continue
        s0 = attempt("s0", [], 0)
        return {
            "ok": True,
            "modes": modes,
            **option,
            "points": [s0[0], reseed[0], *(built[name][0] for name in SHAPE_POINTS)],
        }
    return {"ok": False, "reason": "no_legal_axis"}


class PilotBackend(TorchBackend):
    """Correctness only, on inputs built from the task's own ``get_inputs()``."""

    def prepare(self, record: dict) -> dict:
        self.module = p2_measure._load_module(Path(record["reference_path"]), "pilot_reference")
        args, mode = init_args(self.module), record["module_mode"]
        self.models["reference"] = build_model(self.module, "Model", args, self.device, mode)
        info = {"module_mode": mode}
        try:
            child = p2_measure._load_module(Path(record["child_code"]), "pilot_child")
            self.models["child"] = build_model(child, "ModelNew", args, self.device, mode)
            info["weight_sync"] = p2_measure._copy_matching_state(self.models["reference"], self.models["child"])
        except Exception as exc:  # noqa: BLE001
            self.load_errors["child"] = f"load: {type(exc).__name__}: {exc}"[:500]
            self.models.pop("child", None)
        for role, model in self.models.items():
            self.snapshots[role] = {key: value.detach().clone() for key, value in model.state_dict().items()}
        return info

    def load_point(self, point: dict) -> None:
        self.point = point
        self.tensors = map_tensors(lambda tensor: tensor.contiguous().to(self.device), materialize(self.module, point))
        self.expected = None

    def _run(self, role: str) -> list:
        self.models[role].load_state_dict(self.snapshots[role])
        outputs = forward(self.models[role], self.tensors, int(self.point["seed"]))
        self._sync()
        return outputs

    def correctness(self, role: str) -> tuple[str, str]:
        started = time.perf_counter()
        try:
            return self._correctness(role)
        finally:
            times = getattr(self, "point_times", None)
            if times is None:
                self.point_times = times = {}
            point = (getattr(self, "point", None) or {}).get("input_id") or "unknown"
            bucket = times.setdefault(point, {})
            bucket[role] = bucket.get(role, 0.0) + (time.perf_counter() - started)

    def _correctness(self, role: str) -> tuple[str, str]:
        if role == "reference":
            try:
                self.expected = self._run("reference")
            except Exception as exc:  # noqa: BLE001
                return UNKNOWN, f"reference: {type(exc).__name__}: {exc}"[:500]
            return (PASS, "") if all_finite(self.expected) else (UNKNOWN, "reference is not finite on this device")
        if role in self.load_errors:
            return FAIL, json.dumps({"lenient": False, "strict": False, "error": self.load_errors[role]})
        results = []
        for _ in range(2):
            try:
                results.append(compare(self._run(role), self.expected))
            except Exception as exc:  # noqa: BLE001
                results.append({"lenient": False, "strict": False, "error": f"{type(exc).__name__}: {exc}"[:500]})
            if len(results) == 1 and results[0]["lenient"]:
                return PASS, json.dumps(results[0])
        if results[1]["lenient"]:
            return UNKNOWN, "correctness_disagreed_on_retry"
        return FAIL, json.dumps(results[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        contract = build_contract(args.reference)
    except Exception as exc:  # noqa: BLE001
        contract = {"ok": False, "reason": "reference_error", "error": f"{type(exc).__name__}: {exc}"[:500]}
    write_json(args.out, contract)


if __name__ == "__main__":
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    main()
