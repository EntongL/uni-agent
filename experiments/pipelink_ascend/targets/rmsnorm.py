"""Frozen residual RMSNorm semantics.

    u = x.float() + residual.float()
    r = rsqrt(sum(u * u, dim=-1) / N + eps)
    y = (u * r * weight.float()).to(float16)

eps is 1e-6. The only output is y. This is the reference for every group.
"""

from __future__ import annotations

import torch


TARGET_ID = "residual_rmsnorm"
EPS = 1e-6


def target_spec(block_n: int) -> dict:
    return {
        "target_id": TARGET_ID,
        "dtype_in": "fp16",
        "output_dtype": "fp16",
        "accumulator_dtype": "fp32",
        "layout": "row_major_contiguous",
        "eps": EPS,
        "outputs": ["y"],
        "tile": {"BLOCK_N": block_n},
        "reduction_axis": -1,
    }


def reference(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    u = x.float() + residual.float()
    mean = (u * u).sum(dim=-1, keepdim=True) / x.shape[-1]
    scale = torch.rsqrt(mean + eps)
    return (u * scale * weight.float()).to(torch.float16)


class EagerResidualRMSNorm:
    """B0 using preallocated FP32 scratch so an NPU graph can replay it.

    The arithmetic matches ``reference``: FP32 add, mean square, rsqrt, weight,
    then one cast to FP16.
    """

    def __init__(self, rows: int, cols: int, eps: float = EPS):
        self.eps = eps
        self.cols = cols
        device = "npu"
        self.x_f = torch.empty(rows, cols, dtype=torch.float32, device=device)
        self.r_f = torch.empty(rows, cols, dtype=torch.float32, device=device)
        self.w_f = torch.empty(cols, dtype=torch.float32, device=device)
        self.u = torch.empty(rows, cols, dtype=torch.float32, device=device)
        self.sq = torch.empty(rows, cols, dtype=torch.float32, device=device)
        self.mean = torch.empty(rows, 1, dtype=torch.float32, device=device)
        self.inv = torch.empty(rows, 1, dtype=torch.float32, device=device)
        self.tmp = torch.empty(rows, cols, dtype=torch.float32, device=device)

    def workspace_bytes(self) -> int:
        buffers = (self.x_f, self.r_f, self.w_f, self.u, self.sq, self.mean, self.inv, self.tmp)
        return int(sum(buf.numel() * buf.element_size() for buf in buffers))

    def __call__(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, y: torch.Tensor) -> None:
        self.x_f.copy_(x)
        self.r_f.copy_(residual)
        self.w_f.copy_(weight)
        torch.add(self.x_f, self.r_f, out=self.u)
        torch.mul(self.u, self.u, out=self.sq)
        torch.sum(self.sq, dim=-1, keepdim=True, out=self.mean)
        self.mean.div_(self.cols)
        self.mean.add_(self.eps)
        torch.rsqrt(self.mean, out=self.inv)
        torch.mul(self.u, self.inv, out=self.tmp)
        torch.mul(self.tmp, self.w_f, out=self.tmp)
        y.copy_(self.tmp)


def make_inputs(kind: str, m: int, n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    if kind == "random":
        x = torch.randn(m, n, generator=g, dtype=torch.float16)
        residual = torch.randn(m, n, generator=g, dtype=torch.float16)
        weight = torch.randn(n, generator=g, dtype=torch.float16)
    elif kind == "zeros":
        x = torch.zeros(m, n, dtype=torch.float16)
        residual = torch.zeros(m, n, dtype=torch.float16)
        weight = torch.ones(n, dtype=torch.float16)
    elif kind == "large":
        x = torch.full((m, n), 8.0, dtype=torch.float16)
        residual = torch.full((m, n), -3.0, dtype=torch.float16)
        weight = torch.full((n,), 0.5, dtype=torch.float16)
    elif kind == "small":
        x = torch.randn(m, n, generator=g, dtype=torch.float32).mul(1e-3).to(torch.float16)
        residual = torch.randn(m, n, generator=g, dtype=torch.float32).mul(1e-3).to(torch.float16)
        weight = torch.randn(n, generator=g, dtype=torch.float32).mul(0.1).add(1.0).to(torch.float16)
    else:
        raise ValueError(kind)
    return x, residual, weight
