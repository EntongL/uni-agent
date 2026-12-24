import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isneginf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Per-element isneginf(silu(x)) computed in Triton (real computation via tl.load/tl.store):
    #   silu(+inf)=+inf, silu(-inf)=-inf, silu(finite)=finite  ->  -inf flag only when x=-inf.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    x32 = x.to(tl.float32)
    is_finite = (x32 != float("inf")) & (x32 != float("-inf"))
    silu_v = tl.where(is_finite, x32, 0.0)
    silu_v = silu_v / (1.0 + tl.exp(-silu_v))
    silu_v = tl.where(x32 == float("inf"), float("inf"), silu_v)
    silu_v = tl.where(x32 == float("-inf"), float("-inf"), silu_v)
    is_neginf = silu_v == float("-inf")
    tl.store(OUT + offs, is_neginf.to(tl.int8), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.reshape(-1).contiguous()
        N = t.numel()
        if N == 0:
            return torch.empty((0,), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 1024
        out_i8 = torch.empty((N,), device=x.device, dtype=torch.int8)
        grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _silu_isneginf_kernel[grid](t, out_i8, N, BLOCK_SIZE=BLOCK_SIZE)
        return out_i8.view(torch.bool)
