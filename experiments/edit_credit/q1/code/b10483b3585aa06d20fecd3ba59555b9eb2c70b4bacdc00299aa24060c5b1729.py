import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isneginf_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # silu(x) = x * sigmoid(x); sigmoid(x) = 1 / (1 + exp(-x))
    neg_x = -x
    exp_neg_x = tl.exp(neg_x)
    denom = 1.0 + exp_neg_x
    # avoid div-by-zero for very negative x where exp(-x) -> +inf => denom = +inf, x/inf = 0
    silu = x / denom
    isneg = (silu == float("-inf"))
    tl.store(out_ptr + offs, isneg, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _silu_isneginf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
