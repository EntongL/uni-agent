import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_rem_kernel(x_ptr, y_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    xv = tl.load(x_ptr + offsets, mask=mask)
    yv = tl.load(y_ptr + offsets, mask=mask)
    mx = tl.maximum(xv, yv)
    r = mx - 2.0 * tl.floor(mx / 2.0)  # torch.remainder semantics
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elem = x.numel()
        xf = x.reshape(-1)
        yf = y.reshape(-1)
        of = out.reshape(-1)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _max_rem_kernel[grid](xf, yf, of, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
