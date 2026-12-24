import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_remainder_kernel(X, Y, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    m = tl.maximum(x, y)
    # torch.remainder(x, 2) uses floor-based (Python-style) semantics:
    #   r = x - floor(x / d) * d
    # With d = 2 (positive), r is always in [0, 2).
    d = 2.0
    q = tl.floor(m / d)
    r = m - q * d
    tl.store(Out + offsets, r, mask=mask)


def _pick_block_size(n_elements):
    # Reasonable power-of-two block; keeps grid modest.
    return 1024


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        y_in = y.contiguous()
        out = torch.empty_like(x_in)
        x_flat = x_in.reshape(-1)
        y_flat = y_in.reshape(-1)
        out_flat = out.reshape(-1)
        n_elements = x_flat.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = _pick_block_size(n_elements)
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _maximum_remainder_kernel[grid](x_flat, y_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
