"""Turn paired timing tables into R_cal advantages and choose one fixed recipe.

The choice function accepts only the four pilot operators. Screen operators
are rejected so a later table cannot change F, the noise band, or the budget.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict

from experiments.verification_budget.v4_protocol import calibrated_reward

PILOT_OPS = (
    "level1/6_Swish.py",
    "level1/21_Max_reduction_over_a_dimension.py",
    "level1/10_FrobeniusNorm_.py",
    "level3/4_Gemm_Add_ReLU.py",
)
COMMON_INPUTS = ("small-0", "medium-0", "large-0")
F2_INPUTS = (
    "small-0", "medium-0", "large-0",
    "small-1", "medium-1", "large-1",
)
BOUNDARY_INPUTS = tuple(
    f"{stratum}-{offset}"
    for stratum in ("large", "medium", "small")
    for offset in (1, 2, 3)
)
RECIPES = ("F1", "F2", "F3")
LN_103 = math.log(1.03)
ZERO = 1e-6


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def outcome_advantages(scores: list[float]) -> list[float]:
    from experiments.verification_budget.p1_advantage import replay_advantages

    rows = [
        {
            "session_key": f"s{index}",
            "traj_index": 0,
            "uid": "group",
            "score": float(score),
            "advantage": None,
            "tq_key": f"k{index}",
        }
        for index, score in enumerate(scores)
    ]
    return replay_advantages(rows)


def recipe_inputs(name: str) -> dict:
    if name == "F1":
        return {"speed_inputs": COMMON_INPUTS, "blocks": 2, "check_inputs": COMMON_INPUTS}
    if name == "F2":
        return {"speed_inputs": F2_INPUTS, "blocks": 1, "check_inputs": F2_INPUTS}
    if name == "F3":
        return {"speed_inputs": COMMON_INPUTS, "blocks": 1, "check_inputs": COMMON_INPUTS + BOUNDARY_INPUTS}
    raise KeyError(name)


def dense_inputs(available: list[str]) -> dict:
    ordered = [item for item in _all_performance_ids() if item in available]
    return {"speed_inputs": tuple(ordered), "blocks": 8, "check_inputs": tuple(ordered)}


def _all_performance_ids() -> list[str]:
    return [f"{stratum}-{offset}" for stratum in ("small", "medium", "large") for offset in range(4)]


def _stratum(input_id: str) -> str:
    return input_id.split("-", 1)[0]


def member_status(statuses: dict[str, str], input_ids: tuple[str, ...]) -> str:
    seen = []
    for input_id in input_ids:
        status = statuses.get(input_id)
        if status is None:
            return "unknown"
        seen.append(status)
    if any(status == "unknown" for status in seen):
        return "unknown"
    if any(status == "invalid" for status in seen):
        return "invalid"
    if any(status == "compile_fail" for status in seen):
        return "compile_fail"
    if any(status == "wrong" for status in seen):
        return "wrong"
    if seen and all(status == "pass" for status in seen):
        return "pass"
    return "unknown"


def member_log_speed(blocks: dict[str, list[float]], input_ids: tuple[str, ...], n_blocks: int) -> float | None:
    by_stratum: dict[str, list[float]] = defaultdict(list)
    for input_id in input_ids:
        samples = list(blocks.get(input_id) or [])[:n_blocks]
        if len(samples) < n_blocks:
            return None
        by_stratum[_stratum(input_id)].append(median(samples))
    if set(by_stratum) != {"small", "medium", "large"}:
        return None
    return sum(sum(values) / len(values) for values in by_stratum.values()) / 3


def score_members(members: list[dict], spec: dict, delta: float) -> dict:
    """Score one session. ``members`` follow trainer session order."""
    statuses = []
    speeds = []
    for member in members:
        status = member_status(member["status"], spec["check_inputs"])
        statuses.append(status)
        if status == "pass":
            speed = member_log_speed(member["blocks"], spec["speed_inputs"], spec["blocks"])
            if speed is None:
                return {"ok": False, "reason": "missing_speed_block"}
            speeds.append(speed)
        else:
            speeds.append(None)
    if any(status == "unknown" for status in statuses):
        return {"ok": False, "reason": "unknown_member_status"}
    rewards = calibrated_reward(statuses, speeds, delta)
    advantages = outcome_advantages(rewards)
    return {
        "ok": True,
        "status": statuses,
        "log_speed": speeds,
        "reward": rewards,
        "advantage": advantages,
    }


def mse(left: list[float], right: list[float]) -> float:
    return sum((a - b) ** 2 for a, b in zip(left, right, strict=True)) / len(left)


def sign_of(value: float) -> int:
    if value > ZERO:
        return 1
    if value < -ZERO:
        return -1
    return 0


def aa_delta(abs_log_gaps: list[float]) -> float:
    if len(abs_log_gaps) < 40:
        raise ValueError("A/A needs 40 block gaps before a noise band is frozen")
    ordered = sorted(abs_log_gaps)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return max(LN_103, ordered[index])


def _confirmed_wrong(member_a: dict, member_b: dict) -> bool:
    inputs = _all_performance_ids()
    wrong_a = member_status(member_a["status"], tuple(inputs)) == "wrong"
    wrong_b = member_status(member_b["status"], tuple(inputs)) == "wrong"
    return wrong_a and wrong_b


def affordable_f3(op: dict, budget: float) -> dict | None:
    """Buy the frozen boundary prefix that still fits inside B."""
    spec = {"speed_inputs": COMMON_INPUTS, "blocks": 1, "check_inputs": COMMON_INPUTS}
    if _recipe_cost(op, spec) > budget + 1e-9:
        return None
    chosen = list(COMMON_INPUTS)
    for input_id in BOUNDARY_INPUTS:
        trial = {"speed_inputs": COMMON_INPUTS, "blocks": 1, "check_inputs": tuple(chosen + [input_id])}
        if _recipe_cost(op, trial) > budget + 1e-9:
            break
        chosen.append(input_id)
        spec = trial
    return spec


def compare_recipe(op: dict, recipe: str, delta: float, spec: dict | None = None) -> dict:
    spec = spec or recipe_inputs(recipe)
    dense = dense_inputs(list(op["inputs"]))
    scored = {}
    for session in ("A", "B"):
        scored[session] = {
            "fixed": score_members(op["sessions"][session], spec, delta),
            "dense": score_members(op["sessions"][session], dense, delta),
        }
        if not scored[session]["fixed"]["ok"] or not scored[session]["dense"]["ok"]:
            return {"ok": False, "reason": scored[session]["fixed"].get("reason") or scored[session]["dense"].get("reason")}
    losses = []
    false_accepts = 0
    wrong_positive = 0
    for observed, truth in (("A", "B"), ("B", "A")):
        fixed = scored[observed]["fixed"]["advantage"]
        reference = scored[truth]["dense"]["advantage"]
        losses.append(mse(fixed, reference))
        for index, member_a in enumerate(op["sessions"]["A"]):
            member_b = op["sessions"]["B"][index]
            if not _confirmed_wrong(member_a, member_b):
                continue
            if scored[observed]["fixed"]["status"][index] == "pass":
                false_accepts += 1
            if sign_of(scored[observed]["fixed"]["advantage"][index]) > 0:
                wrong_positive += 1
    cost = _recipe_cost(op, spec)
    return {
        "ok": True,
        "loss": sum(losses) / len(losses),
        "losses": losses,
        "false_accepts": false_accepts,
        "wrong_positive": wrong_positive,
        "cost_s": cost,
        "advantages": {
            "fixed_a": scored["A"]["fixed"]["advantage"],
            "fixed_b": scored["B"]["fixed"]["advantage"],
            "ref_a": scored["A"]["dense"]["advantage"],
            "ref_b": scored["B"]["dense"]["advantage"],
        },
    }


def _recipe_cost(op: dict, spec: dict) -> float:
    cost = float(op.get("compile_s") or 0.0)
    paid_checks = set()
    for input_id in spec["check_inputs"]:
        if input_id in paid_checks:
            continue
        paid_checks.add(input_id)
        cost += float(op["check_s"].get(input_id, 0.0))
    for input_id in spec["speed_inputs"]:
        blocks = op["block_s"].get(input_id) or []
        cost += sum(float(value) for value in blocks[: spec["blocks"]])
    return cost


def choose_fixed_recipe(pilot_ops: list[dict], deltas: dict[str, float], budgets: dict[str, float]) -> dict:
    names = [row["op_id"] for row in pilot_ops]
    if len(names) != 4 or set(names) != set(PILOT_OPS):
        raise ValueError("F is chosen from the four pilot operators only")
    comparable = [
        row for row in pilot_ops
        if row.get("two_distinct_correct")
    ]
    table = []
    for recipe in RECIPES:
        losses = []
        false_accepts = 0
        wrong_positive = 0
        feasible = True
        per_op = []
        for row in pilot_ops:
            spec = None
            if recipe == "F3":
                spec = affordable_f3(row, budgets[row["family"]])
                if spec is None:
                    feasible = False
                    per_op.append({"op_id": row["op_id"], "ok": False, "reason": "f3_prefix_exceeds_budget"})
                    continue
            compared = compare_recipe(row, recipe, deltas[row["family"]], spec)
            per_op.append({"op_id": row["op_id"], **{key: compared.get(key) for key in ("ok", "reason", "loss", "cost_s", "false_accepts", "wrong_positive", "advantages")}})
            if not compared["ok"]:
                feasible = False
                continue
            if compared["cost_s"] > budgets[row["family"]] + 1e-9:
                feasible = False
            losses.append(compared["loss"])
            false_accepts += compared["false_accepts"]
            wrong_positive += compared["wrong_positive"]
        table.append(
            {
                "recipe": recipe,
                "feasible": feasible and len(losses) == 4,
                "loss": None if len(losses) != 4 else sum(losses) / len(losses),
                "false_accepts": false_accepts,
                "wrong_positive": wrong_positive,
                "cost_s": sum((item.get("cost_s") or 0) for item in per_op),
                "per_op": per_op,
            }
        )
    feasible = [row for row in table if row["feasible"]]
    if not comparable or not feasible:
        return {
            "frozen": False,
            "reason": "no_two_distinct_correct_implementations" if not comparable else "no_feasible_recipe",
            "table": table,
            "read_ops": names,
        }
    feasible.sort(key=lambda row: (row["loss"], row["false_accepts"], row["cost_s"], RECIPES.index(row["recipe"])))
    winner = feasible[0]
    return {"frozen": True, "recipe": winner["recipe"], "table": table, "read_ops": names, "reason": "minimum_advantage_mse"}


def _sign_errors(fixed: list[float], truth: list[float]) -> set[int]:
    return {index for index, (left, right) in enumerate(zip(fixed, truth, strict=True)) if sign_of(left) != sign_of(right)}


def _proposals(op: dict, spec: dict) -> list[tuple]:
    proposals = []
    extra_checks = [item for item in BOUNDARY_INPUTS if item not in spec["check_inputs"] and item in op["check_s"]]
    if extra_checks:
        added = extra_checks[0]
        proposals.append(("Check", {**spec, "check_inputs": tuple(list(spec["check_inputs"]) + [added])}, added, ""))
    else:
        proposals.append(("Check", None, "", ""))
    extra_inputs = [item for item in _all_performance_ids() if item not in spec["speed_inputs"] and item in op["block_s"]]
    if extra_inputs:
        added = extra_inputs[0]
        checks = tuple(dict.fromkeys(list(spec["check_inputs"]) + [added]))
        proposals.append(
            (
                "Expand",
                {"speed_inputs": tuple(list(spec["speed_inputs"]) + [added]), "blocks": spec["blocks"], "check_inputs": checks},
                added,
                "",
            )
        )
    else:
        proposals.append(("Expand", None, "", ""))
    repeat_at = next(
        (item for item in spec["speed_inputs"] if len(op["block_s"].get(item) or []) > spec["blocks"]),
        "",
    )
    if repeat_at:
        proposals.append(("Repeat", {**spec, "blocks": spec["blocks"] + 1}, repeat_at, str(spec["blocks"])))
    else:
        proposals.append(("Repeat", None, "", ""))
    return proposals


def marginal_actions(op: dict, recipe: str, delta: float, budget: float) -> list[dict]:
    """One extra purchase at a time. The oracle may read the other session and cannot choose F."""
    spec = recipe_inputs(recipe) if recipe != "F3" else affordable_f3(op, budget)
    if spec is None:
        return []
    base = compare_recipe(op, recipe, delta, spec)
    if not base["ok"]:
        return []
    directions = (
        ("A_observed_B_truth", 0, "ref_b", "fixed_a"),
        ("B_observed_A_truth", 1, "ref_a", "fixed_b"),
    )
    rows = []
    evaluated = []
    for name, new_spec, input_id, block_id in _proposals(op, spec):
        after = None if new_spec is None else compare_recipe(op, recipe, delta, new_spec)
        evaluated.append((name, new_spec, input_id, block_id, after))
    for direction, index, truth_key, fixed_key in directions:
        before_errors = _sign_errors(base["advantages"][fixed_key], base["advantages"][truth_key])
        before_loss = base["losses"][index]
        before_cost = base["cost_s"]
        feasible_after = [("current", spec, base)]
        for name, new_spec, input_id, block_id, after in evaluated:
            row = {
                "op_id": op["op_id"],
                "family": op["family"],
                "group_id": op.get("group_id", ""),
                "direction": direction,
                "comparison": "one_added_purchase",
                "action": name,
                "input_id": input_id,
                "block_id": block_id,
                "feasible": False,
                "cost_before_s": before_cost,
                "cost_after_s": "",
                "loss_before": before_loss,
                "loss_after": "",
                "delta_loss": "",
                "corrected": "",
                "new_error": "",
                "efficiency_per_s": "",
                "cause": "no_remaining_purchase",
                "deployable": True,
            }
            if after is not None and after["ok"]:
                after_errors = _sign_errors(after["advantages"][fixed_key], after["advantages"][truth_key])
                extra = after["cost_s"] - before_cost
                delta_loss = after["losses"][index] - before_loss
                row.update(
                    {
                        "feasible": True,
                        "cost_after_s": after["cost_s"],
                        "loss_after": after["losses"][index],
                        "delta_loss": delta_loss,
                        "corrected": len(before_errors - after_errors),
                        "new_error": len(after_errors - before_errors),
                        "efficiency_per_s": "" if extra <= 1e-12 else (-delta_loss) / extra,
                        "cause": "measured_prefix",
                    }
                )
                feasible_after.append((name, new_spec, after))
            elif after is not None:
                row["cause"] = after.get("reason") or "not_scored"
            rows.append(row)
        best_name, _best_spec, best = min(feasible_after, key=lambda item: item[2]["losses"][index])
        best_errors = _sign_errors(best["advantages"][fixed_key], best["advantages"][truth_key])
        extra = best["cost_s"] - before_cost
        delta_loss = best["losses"][index] - before_loss
        rows.append(
            {
                "op_id": op["op_id"],
                "family": op["family"],
                "group_id": op.get("group_id", ""),
                "direction": direction,
                "comparison": "oracle_reads_other_session",
                "action": "Oracle",
                "input_id": best_name,
                "block_id": "",
                "feasible": True,
                "cost_before_s": before_cost,
                "cost_after_s": best["cost_s"],
                "loss_before": before_loss,
                "loss_after": best["losses"][index],
                "delta_loss": delta_loss,
                "corrected": len(before_errors - best_errors),
                "new_error": len(best_errors - before_errors),
                "efficiency_per_s": "" if extra <= 1e-12 else (-delta_loss) / extra,
                "cause": "oracle_not_used_to_choose_F",
                "deployable": False,
            }
        )
    return rows


def budget_from_f2(pilot_ops: list[dict]) -> dict[str, float]:
    """Per-family ceiling is that family's measured 6-input, 1-block cost."""
    budgets = {}
    for row in pilot_ops:
        compared = _recipe_cost(row, recipe_inputs("F2"))
        budgets[row["family"]] = compared
    conservative = max(budgets.values()) if budgets else 0.0
    for family in ("loss", "softmax", "scan"):
        budgets[family] = conservative
    return budgets
