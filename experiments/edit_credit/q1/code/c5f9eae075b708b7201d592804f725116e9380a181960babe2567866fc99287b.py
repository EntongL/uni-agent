import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_elementwise_kernel(x_ptr, elem_ptr, isin_out_ptr, total_x, actual_elem_n,
                             ELEM_N: tl.constexpr, BLOCK_X: tl.constexpr, BLOCK_E: tl.constexpr):
    """For each x element, compute whether it is in elements. Write 1/0 to isin_out."""
    pid = tl.program_id(0)
    xidx = tl.arange(0, BLOCK_X)
    eidx = tl.arange(0, BLOCK_E)

    x_start = pid * BLOCK_X
    xoffs = x_start + xidx
    xmask = xoffs < total_x
    xv = tl.load(x_ptr + xoffs, mask=xmask, other=0.0)

    # For each x element in this block, check membership in elements
    # We'll accumulate a per-x-element "found" flag
    # Since we can't easily do per-element reduction over elements in Triton,
    # we loop over element tiles and OR into a running per-x result.
    # But Triton doesn't support mutable per-lane state easily in loops.
    # Instead, we do: for each element tile, compute (BLOCK_X, BLOCK_E) cmp,
    # reduce over E axis to get (BLOCK_X,), then OR across tiles.

    result = tl.zeros((BLOCK_X,), dtype=tl.int1)
    for es in range(0, ELEM_N, BLOCK_E):
        eoffs = es + eidx
        emask = eoffs < actual_elem_n
        ev = tl.load(elem_ptr + eoffs, mask=emask, other=0.0)
        cmp = (xv[:, None] == ev[None, :])
        valid = (xmask[:, None] & emask[None, :])
        cmp = cmp & valid
        # reduce over element axis: (BLOCK_X,)
        tile_hit = tl.max(cmp.to(tl.int8), axis=1).to(tl.int1)
        result = result | tile_hit

    tl.store(isin_out_ptr + xoffs, result.to(tl.int8), mask=xmask)


@triton.jit
def _any_reduce_kernel(isin_ptr, out_ptr, total_x, BLOCK_SIZE: tl.constexpr):
    """Reduce the isin buffer to a single bool via OR."""
    found = tl.zeros((), dtype=tl.int1)
    for start in range(0, total_x, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total_x
        vals = tl.load(isin_ptr + offs, mask=mask, other=0)
        chunk_max = tl.max(vals.to(tl.int1))
        found = found | chunk_max
    tl.store(out_ptr, found)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x_1d = x.reshape(-1)
        total_x = x_1d.numel()
        elem_n = elements.numel()

        epow2 = 1
        while epow2 < elem_n:
            epow2 *= 2

        if epow2 != elem_n:
            padded = torch.zeros(epow2, device=elements.device, dtype=elements.dtype)
            padded[:elem_n] = elements
            elems_arg = padded
        else:
            elems_arg = elements

        device = x.device
        isin_buf = torch.empty(total_x, dtype=torch.int8, device=device)
        out = torch.empty((), dtype=torch.bool, device=device)

        BLOCK_X = 32
        BLOCK_E = 32
        n_prog = triton.cdiv(total_x, BLOCK_X)
        _isin_elementwise_kernel[(n_prog,)](
            x_1d, elems_arg, isin_buf,
            total_x, elem_n,
            ELEM_N=epow2,
            BLOCK_X=BLOCK_X,
            BLOCK_E=BLOCK_E,
        )

        _any_reduce_kernel[(1,)](
            isin_buf, out, total_x,
            BLOCK_SIZE=256,
        )

        return out
