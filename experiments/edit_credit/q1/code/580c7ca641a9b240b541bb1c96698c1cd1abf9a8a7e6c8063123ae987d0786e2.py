import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_square_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    sq = x * x
    # SiLU(t) = t * sigmoid(t)
    sig = tl.sigmoid(sq)
    res = sq * sig
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        # grid over contiguous elements; flatten via view
        xf = x.reshape(-1)
        of = out.reshape(-1)
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_square_kernel[grid](xf, of, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(1, 10, 5)]


def get_init_inputs():
    return []
