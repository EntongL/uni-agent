import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(
    x_ptr,
    elem_ptr,
    out_ptr,
    TOT,
    E,
    BLOCK_X: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    # Number of x-tiles total
    ntile_x = (TOT + BLOCK_X - 1) // BLOCK_X

    # Each program processes tiles: pid, pid+npg, pid+2*npg, ...
    # Accumulate whether this program found any match
    found = 0

    for t in range(pid, ntile_x, npg):
        xi = t * BLOCK_X + tl.arange(0, BLOCK_X)
        xm = xi < TOT
        xv = tl.load(x_ptr + xi, mask=xm, other=float('nan'))

        # For each x in this tile, check membership in elements
        tile_hit = tl.zeros((BLOCK_X,), dtype=tl.int32)
        for e0 in range(0, E, BLOCK_E):
            ei = e0 + tl.arange(0, BLOCK_E)
            em = ei < E
            ev = tl.load(elem_ptr + ei, mask=em, other=float('nan'))
            eq = (xv[:, None] == ev[None, :]).to(tl.int32)
            any_eq = tl.max(eq, axis=1)
            tile_hit = tile_hit | any_eq

        tile_any = tl.max(tile_hit)
        found = found | tile_any

    # Atomically OR into the global output (int8: 0 or 1)
    tl.atomic_max(out_ptr, found.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        M, N = x.shape
        E = elements.shape[0]
        dev = x.device
        tot = M * N

        xc = x.contiguous()
        ec = elements.contiguous()

        out = torch.zeros(1, dtype=torch.int8, device=dev)

        # Fixed grid of 256 programs
        NP = 256
        BX = 32
        BE = 32

        _isin_any_kernel[(NP,)](
            xc, ec, out,
            tot, E,
            BLOCK_X=BX,
            BLOCK_E=BE,
        )

        return out.to(torch.bool).reshape(())
