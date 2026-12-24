import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(x_ptr, o_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask)
    a = tl.abs(vals)
    inf = a == float("inf")
    tl.store(o_ptr + offs, inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.detach()
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        N = x.numel()
        if N == 0:
            return out
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
