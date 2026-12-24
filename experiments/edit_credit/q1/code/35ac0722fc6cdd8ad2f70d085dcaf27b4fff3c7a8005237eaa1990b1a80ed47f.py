import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    res = (x == float("inf")) | (x == float("-inf"))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        out = torch.empty(N, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _flatten_isinf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
