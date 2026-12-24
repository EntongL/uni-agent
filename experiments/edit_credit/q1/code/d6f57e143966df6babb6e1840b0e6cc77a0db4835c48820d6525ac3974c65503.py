import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, OUT, N: tl.constexpr, K, R):
    b = tl.program_id(0)
    k = tl.program_id(1)
    offs = tl.arange(0, N)
    mask = offs < R
    acc = tl.zeros([N], dtype=tl.int32)
    base = (b * R + k) * N
    for r in range(0, R):
        ptr = X + (base + r) * K + offs
        v = tl.load(ptr, mask=mask, other=0.0)
        e = tl.erf(v)
        acc = tl.maximum(acc, tl.where(e != 0, 1, 0))
    optr = OUT + b * R + k
    tl.store(optr, tl.max(acc), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, R, K = x.shape
        N = max(triton.next_power_of_2(R), 1)
        out = torch.empty((B, K), dtype=torch.bool, device=x.device)
        grid = (B, K)
        _erf_any_kernel[grid](x, out, N, K, R)
        return out
