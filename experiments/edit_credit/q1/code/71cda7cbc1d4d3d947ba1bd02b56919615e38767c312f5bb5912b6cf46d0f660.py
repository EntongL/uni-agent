import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_row_kernel(
    x_ptr,
    elem_ptr,
    hits_ptr,
    N,
    E,
    x_row_stride,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """
    Grid: (M,) - one program per row.
    For row r, load x[r, 0:N] and check each element against elem[0:E].
    Store per-element isin result to hits_ptr[r * N + j].
    """
    r = tl.program_id(0)

    j_idx = tl.arange(0, BLOCK_N)
    j_mask = j_idx < N

    # Load full row: (BLOCK_N,)
    x_row = tl.load(x_ptr + r * x_row_stride + j_idx, mask=j_mask, other=float('nan'))

    # For each element in the row, check membership in elem
    # We process elements in chunks of BLOCK_E
    # result[j] = 1 if x_row[j] is in elem, else 0
    res = tl.zeros((BLOCK_N,), dtype=tl.int32)

    for e0 in range(0, E, BLOCK_E):
        e_idx = e0 + tl.arange(0, BLOCK_E)
        e_m = e_idx < E
        ev = tl.load(elem_ptr + e_idx, mask=e_m, other=float('nan'))

        # (BLOCK_N, BLOCK_E)
        eq = (x_row[:, None] == ev[None, :]).to(tl.int32)
        hit = tl.max(eq, axis=1)  # (BLOCK_N,)
        res = res | hit

    # Store per-element isin results
    tl.store(hits_ptr + r * N + j_idx, res, mask=j_mask)


@triton.jit
def _any_kernel(
    hits_ptr,
    out_ptr,
    TOTAL,
    BLOCK_SZ: tl.constexpr,
):
    """
    Grid: (cdiv(TOTAL, BLOCK_SZ),)
    Each program reduces a chunk of hits to a local max, stores to out_ptr[pid].
    """
    pid = tl.program_id(0)
    start = pid * BLOCK_SZ
    idx = start + tl.arange(0, BLOCK_SZ)
    m = idx < TOTAL
    vals = tl.load(hits_ptr + idx, mask=m, other=0)
    tl.store(out_ptr + pid, tl.max(vals))


@triton.jit
def _scalar_kernel(
    part_ptr,
    final_ptr,
    NP,
    BLK: tl.constexpr,
):
    """Single program reduces all partials to one scalar."""
    idx = tl.arange(0, BLK)
    m = idx < NP
    v = tl.load(part_ptr + idx, mask=m, other=0)
    tl.store(final_ptr, tl.max(v))


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        M, N = x.shape
        E = elements.shape[0]
        dev = x.device

        xc = x.contiguous()
        ec = elements.contiguous()
        total = M * N

        # Per-element isin buffer
        hits = torch.empty(total, dtype=torch.int32, device=dev)

        BN = triton.next_power_of_2(N)
        BE = 32
        if E > BE:
            BE = triton.next_power_of_2(E)

        _isin_row_kernel[(M,)](
            xc, ec, hits,
            N, E, xc.stride(0),
            BLOCK_N=BN,
            BLOCK_E=BE,
        )

        # Reduce to partials
        RB = 256
        npart = triton.cdiv(total, RB)
        parts = torch.empty(npart, dtype=torch.int32, device=dev)
        _any_kernel[(npart,)](
            hits, parts, total,
            BLOCK_SZ=RB,
        )

        # Final scalar
        fin = torch.empty(1, dtype=torch.int32, device=dev)
        FB = triton.next_power_of_2(npart)
        if FB < 16:
            FB = 16
        _scalar_kernel[(1,)](
            parts, fin, npart,
            BLK=FB,
        )

        return fin.reshape(()).to(torch.bool)
