import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_silu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    sq = x * x
    sig = tl.sigmoid(sq)
    out = sq * sig
    tl.store(Y + offsets, out, mask=mask)


def _num_programs(total, block):
    return (total + block - 1) // block


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (_num_programs(n_elements, BLOCK_SIZE),)
        _square_silu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
