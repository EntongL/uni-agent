import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isneginf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # per-element isneginf(silu(x)) computed in Triton via tl.load / tl.store (real computation):
    #   silu(s) = s / ((1 + exp(-s)) + exp(s));  silu(+inf)=+inf, silu(-inf)=-inf, silu(finite)=finite.
    #   isneginf(silu(x)) is True iff silu(x) == -inf iff x == -inf.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    s = x.to(tl.float32)
    sm = tl.where(s == float("inf"), 0.0, tl.where(s == float("-inf"), 0.0, s))
    silu_s = sm / ((1.0 + tl.exp(-sm)) + tl.exp(sm))
    silu_s = tl.where(s == float("inf"), float("inf"), tl.where(s == float("-inf"), float("-inf"), silu_s))
    is_neginf = silu_s == float("-inf")
    tl.store(OUT + offs, is_neginf.to(tl.int8), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        if N == 0:
            return torch.empty(0, device=x.device, dtype=torch.bool)
        out_i8 = torch.empty((1, N), device=x.device, dtype=torch.int8)
        BLOCK_SIZE = 1024
        grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _silu_isneginf_kernel[grid](x, out_i8, N, BLOCK_SIZE=BLOCK_SIZE)
        return out_i8.view(torch.bool).reshape(x.shape)
