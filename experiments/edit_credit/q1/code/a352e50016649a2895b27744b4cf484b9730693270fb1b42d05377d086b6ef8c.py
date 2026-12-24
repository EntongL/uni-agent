import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(x_ptr, elem_ptr, out_ptr, total_x, elem_n,
                     BX: tl.constexpr, BE: tl.constexpr):
    """
    Fixed grid of 256 programs. Each program loops over strided tiles of x.
    For each tile, checks if any x element is in elements.
    Accumulates local result, stores to out_ptr via atomic_or at end.
    Uses tl.num_programs(0) for strided tile assignment.
    """
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    xi = tl.arange(0, BX)
    ei = tl.arange(0, BE)

    # Total number of tiles
    n_tiles = (total_x + BX - 1) // BX

    local_hit = tl.zeros((), dtype=tl.int32)

    # Each program handles tiles: pid, pid+npg, pid+2*npg, ...
    for tile_idx in range(pid, n_tiles, npg):
        start = tile_idx * BX
        xoffs = start + xi
        xmask = xoffs < total_x
        xv = tl.load(x_ptr + xoffs, mask=xmask, other=0.0)

        for eo in range(0, elem_n, BE):
            eoffs = eo + ei
            emask = eoffs < elem_n
            ev = tl.load(elem_ptr + eoffs, mask=emask, other=0.0)
            c = (xv[:, None] == ev[None, :])
            v = xmask[:, None] & emask[None, :]
            c = c & v
            h = tl.max(c.to(tl.int32))
            local_hit = local_hit | h

    tl.atomic_or(out_ptr, local_hit)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x_flat = x.view(-1)
        total_x = x_flat.numel()
        elem_n = elements.numel()

        out_int = torch.zeros(1, dtype=torch.int32, device=x.device)

        BX = 64
        BE = 64
        NPROG = 256

        _isin_any_kernel[(NPROG,)](
            x_flat, elements, out_int,
            total_x, elem_n,
            BX=BX, BE=BE,
        )

        return out_int[0].to(torch.bool)
