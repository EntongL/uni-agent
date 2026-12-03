"""Frozen GEMM + bias + activation semantics.

    acc = A.float() @ B.float() + bias.float()
    y = cast_fp16(activation(acc))

The first cast is at the store. ReLU and SiLU are different targets.
"""

from __future__ import annotations

import torch


TILE = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}


def target_spec(activation: str) -> dict:
    return {
        "target_id": f"gemm_bias_{activation}",
        "dtype_in": "fp16",
        "output_dtype": "fp16",
        "accumulator_dtype": "fp32",
        "layout": "row_major_contiguous",
        "activation": activation,
        "outputs": ["y"],
        "tile": dict(TILE),
        "reduction_axis": "K",
    }


def _activate(acc: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "relu":
        return torch.relu(acc)
    if activation == "silu":
        return acc * torch.sigmoid(acc)
    raise ValueError(activation)


def reference(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor, activation: str) -> torch.Tensor:
    acc = a.float() @ b.float() + bias.float()
    return _activate(acc, activation).to(torch.float16)


def make_inputs(kind: str, m: int, n: int, k: int, seed: int):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    if kind == "random":
        a = torch.randn(m, k, generator=g, dtype=torch.float16)
        b = torch.randn(k, n, generator=g, dtype=torch.float16)
        bias = torch.randn(n, generator=g, dtype=torch.float16)
    elif kind == "zeros":
        a = torch.zeros(m, k, dtype=torch.float16)
        b = torch.zeros(k, n, dtype=torch.float16)
        bias = torch.zeros(n, dtype=torch.float16)
    elif kind == "relu_cutoff":
        a = torch.zeros(m, k, dtype=torch.float16)
        b = torch.zeros(k, n, dtype=torch.float16)
        bias = torch.full((n,), -1.0, dtype=torch.float16)
    elif kind == "bias_only":
        a = torch.zeros(m, k, dtype=torch.float16)
        b = torch.zeros(k, n, dtype=torch.float16)
        bias = torch.full((n,), 0.5, dtype=torch.float16)
    else:
        raise ValueError(kind)
    return a, b, bias


class EagerGemmEpilogue:
    """B0 with preallocated FP32 buffers so an NPU graph can replay it."""

    def __init__(self, m: int, n: int, k: int, activation: str):
        self.activation = activation
        self.a_f = torch.empty(m, k, dtype=torch.float32, device="npu")
        self.b_f = torch.empty(k, n, dtype=torch.float32, device="npu")
        self.acc = torch.empty(m, n, dtype=torch.float32, device="npu")
        self.bias_f = torch.empty(n, dtype=torch.float32, device="npu")

    def workspace_bytes(self) -> int:
        buffers = (self.a_f, self.b_f, self.acc, self.bias_f)
        return int(sum(buf.numel() * buf.element_size() for buf in buffers))

    def __call__(self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor, y: torch.Tensor) -> None:
        self.a_f.copy_(a)
        self.b_f.copy_(b)
        self.bias_f.copy_(bias)
        torch.matmul(self.a_f, self.b_f, out=self.acc)
        self.acc.add_(self.bias_f)
        if self.activation == "relu":
            self.acc.clamp_(min=0)
        elif self.activation == "silu":
            self.acc.mul_(torch.sigmoid(self.acc))
        else:
            raise ValueError(self.activation)
        y.copy_(self.acc)
