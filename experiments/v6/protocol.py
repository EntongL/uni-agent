"""Paired prompt pilot. Only trusted, versioned Q1b references are loaded here."""
import ast
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
Q1B = ROOT / "experiments/edit_credit/q1b"
MODEL = "Qwen3.8-27B"
# family, reference directory, shapes with 0 denoting the variable axis, lower/upper bounds
SPECS = {
    "relu": ("elementwise", "level1_2_ReLU.py", [(192, 0)], 64, 8192),
    "tanh": ("elementwise", "level1_5_Tanh.py", [(192, 0)], 64, 8192),
    "mean": ("reduction", "level1_20_Mean_reduction_over_a_dimension.py", [(16, 0, 48)], 8, 1024),
    "max": ("reduction", "level1_21_Max_reduction_over_a_dimension.py", [(16, 0, 48)], 8, 1024),
    "softmax": ("softmax", "level1_8_Softmax.py", [(48, 0)], 32, 4096),
    "logsoftmax": ("softmax", "level1_9_LogSoftmax.py", [(48, 0)], 32, 4096),
    "l1": ("normalization", "level1_11_L1Norm_.py", [(96, 0)], 32, 2048),
    "l2": ("normalization", "level1_12_L2Norm_.py", [(96, 0)], 32, 2048),
    "mm": ("gemm", "level2_1_Square_matrix_multiplication_.py", [(0, 0), (0, 0)], 16, 512),
    "bmm": ("gemm", "level2_3_Batched_matrix_multiplication.py", [(4, 0, 96), (4, 96, 80)], 8, 512),
    "linear_relu": ("fused", "level3_4_Gemm_Add_ReLU.py", [(0, 8192)], 8, 384),
    "linear_bn": ("fused", "level3_3_Gemm_BatchNorm_GELU_ReLU.py", [(0, 4096)], 4, 128),
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def public(op):
    _, directory, pattern, _, _ = SPECS[op]
    src = (Q1B / "agent_visible" / directory / "reference.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "get_inputs")
    shapes = [tuple(ast.literal_eval(a) for a in n.args) for n in ast.walk(fn)
              if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "rand"]
    size = next(d for p, shape in zip(pattern, shapes) for v, d in zip(p, shape) if not v)
    if shapes != dimensions(op, size):
        raise ValueError(f"Public shape mismatch for {op}")
    return src, size


def dimensions(op, size):
    _, _, pattern, lo, hi = SPECS[op]
    if not lo <= size <= hi:
        raise ValueError(f"Out of domain for {op}")
    return [tuple(d or size for d in shape) for shape in pattern]


def prompt(op, arm):
    _, _, pattern, lo, hi = SPECS[op]
    text = (
        "Read reference.py. Write a complete Ascend Triton implementation in kernel_code.py, "
        "with class ModelNew matching Model's constructor, state and forward semantics. "
        "Use a real @triton.jit kernel with tl.load and tl.store. No PyTorch fallback, "
        "no __call__ override. Optimize correctness and speed. Only read reference.py and "
        "your kernel_code.py. Write only kernel_code.py. An external verifier runs after you stop."
    )
    if arm == "G1":
        shapes = ", ".join("[" + ", ".join(str(n or "D") for n in shape) + "]" for shape in pattern)
        text += (
            f"\nSupport every contiguous float32 input of shape(s) {shapes}, where the same integer "
            f"D ranges from {lo} to {hi} inclusive, including non-divisible sizes. Keep all other "
            "dimensions and constructor arguments fixed. The example in get_inputs is only one input. "
            "Correctness and speed will also be evaluated on unseen shapes."
        )
    elif arm != "G0":
        raise ValueError(arm)
    return text


def schedule():
    rng = random.Random(20261229)
    order = list(SPECS)
    first = {op: rng.sample([0, 0, 1, 1], 4) for op in order}
    first["relu"] = [0, 1, 1, 0]
    jobs = []
    for rep in range(4):
        rng.shuffle(order)
        if not rep:
            order.remove("relu")
            order.insert(0, "relu")
        for op in order:
            for j in range(2):
                arm = "G" + str(j ^ first[op][rep])
                jobs.append(dict(op=op, arm=arm, rep=rep, id=f"{op}-{rep}-{arm}",
                                 family=SPECS[op][0], prompt_sha=digest(prompt(op, arm))))
    return jobs


def points(op, seed):
    _, size = public(op)
    _, _, _, lo, hi = SPECS[op]
    rng = random.Random(f"{seed}/{op}")
    values = [size, size + 1, size - 1, size + 17, size // 2]
    for start, stop in [(lo, size), (size + 1, hi + 1)]:
        choices = [n for n in range(start, stop) if n not in values]
        for i in range(3):
            band = choices[i * len(choices) // 3:(i + 1) * len(choices) // 3]
            values.append(rng.choice(band))
    assert len(set(values)) == 11
    return [{"point": f"h{i}" if i else "reseed", "size": n, "seed": rng.randrange(1, 2**31)}
            for i, n in enumerate(values)]


def reference(op, point=None):
    src, _ = public(op)
    if point is None:
        return src
    # Replace only the factory. Keep initialization, Model and all globals unchanged.
    lines = src.splitlines(keepends=True)
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "get_inputs")
    tensors = ", ".join(f"torch.rand({shape}, dtype=torch.float32)"
                        for shape in dimensions(op, point["size"]))
    lines[fn.lineno - 1:fn.end_lineno] = [
        f"def get_inputs():\n    torch.manual_seed({point['seed']})\n    return [{tensors}]\n"
    ]
    return "".join(lines)


def check_cpu(contract):
    import torch

    torch.set_num_threads(2)
    with torch.inference_mode():
        for op, inputs in contract.items():
            model = None
            for point in [None, *inputs]:
                env = {}
                exec(compile(reference(op, point), f"<trusted-q1b-{op}>", "exec"), env)
                if model is None:
                    torch.manual_seed(20261229)
                    model = env["Model"](*env["get_init_inputs"]())
                args = env["get_inputs"]()
                size = point["size"] if point else public(op)[1]
                assert [tuple(x.shape) for x in args] == dimensions(op, size)
                assert all(x.is_contiguous() and x.dtype == torch.float32 for x in args)
                if not torch.isfinite(model(*args)).all():
                    raise ValueError(f"Non-finite reference for {op}")


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False)
