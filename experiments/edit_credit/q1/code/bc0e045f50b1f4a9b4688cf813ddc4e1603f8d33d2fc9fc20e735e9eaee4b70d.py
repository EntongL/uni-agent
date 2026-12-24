import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_remainder_kernel(x_ptr, y_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    mx = tl.maximum(x, y)
    two = tl.full((), 2, dtype=mx.dtype)
    # torch.remainder(mx, 2): fmod-like result matching dividend; r = mx - floor(mx / 2) * 2
    q = tl.floor(mx / two)
    r = mx - q * two
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        y_in = y.contiguous()
        out = torch.empty_like(x_in)
        n_elem = x_in.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _maximum_remainder_kernel[grid](x_in, y_in, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
