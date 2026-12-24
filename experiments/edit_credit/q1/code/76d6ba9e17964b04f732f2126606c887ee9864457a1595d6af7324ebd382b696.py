import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_compute_kernel(x_ptr, elem_ptr, partial_ptr, total_x, elem_n,
                         BX: tl.constexpr, BE: tl.constexpr):
    """
    Each program computes whether any element in its x-tile is present in elements.
    Stores 0 or 1 to partial_ptr[pid].
    """
    pid = tl.program_id(0)
    xi = tl.arange(0, BX)
    ei = tl.arange(0, BE)

    x_start = pid * BX
    xoffs = x_start + xi
    xmask = xoffs < total_x
    xv = tl.load(x_ptr + xoffs, mask=xmask, other=0.0)

    hit = tl.zeros((), dtype=tl.int8)
    for eo in range(0, elem_n, BE):
        eoffs = eo + ei
        emask = eoffs < elem_n
        ev = tl.load(elem_ptr + eoffs, mask=emask, other=0.0)
        c = (xv[:, None] == ev[None, :])
        v = xmask[:, None] & emask[None, :]
        c = c & v
        h = tl.max(c.to(tl.int8))
        hit = hit | h

    tl.store(partial_ptr + pid, hit)


@triton.jit
def _reduce_any_kernel(partial_ptr, out_ptr, n_partials, BR: tl.constexpr):
    """OR-reduce the partial results into a single bool output."""
    ri = tl.arange(0, BR)
    vals = tl.load(partial_ptr + ri, mask=ri < n_partials, other=0)
    result = tl.max(vals.to(tl.int1))
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x_flat = x.view(-1)
        total_x = x_flat.numel()
        elem_n = elements.numel()

        BX = 32
        BE = 32
        n_tiles = triton.cdiv(total_x, BX)

        device = x.device
        partials = torch.empty(n_tiles, dtype=torch.int8, device=device)
        out = torch.empty((), dtype=torch.bool, device=device)

        _isin_compute_kernel[(n_tiles,)](
            x_flat, elements, partials,
            total_x, elem_n,
            BX=BX, BE=BE,
        )

        BR = 256
        _reduce_any_kernel[(1,)](
            partials, out, n_tiles,
            BR=BR,
        )

        return out
