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
    # SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    neg_x = tl.exp(-x)
    sig = 1.0 / (1.0 + neg_x)
    silu = x * sig
    isneg = (silu == float("-inf"))
    tl.store(out_ptr + offs, isneg, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        if N == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _silu_isneginf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
