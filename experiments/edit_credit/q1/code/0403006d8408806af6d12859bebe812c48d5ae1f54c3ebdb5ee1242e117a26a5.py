import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_per_elem_kernel(x_ptr, elem_ptr, out_ptr,
                          n_elem,
                          BLOCK_SIZE: tl.constexpr,
                          ELEM_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_mask = offs < n_elem
    x_vals = tl.load(x_ptr + offs, mask=x_mask, other=float('nan'))

    # Load elements in a sub-tile and check membership via broadcasting.
    # We iterate over element tiles to avoid huge 2D tiles.
    hit = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    for e_start in tl.range(0, n_elem, ELEM_BLOCK):
        e_offs = e_start + tl.arange(0, ELEM_BLOCK)
        e_mask = e_offs < n_elem
        e_vals = tl.load(elem_ptr + e_offs, mask=e_mask, other=float('nan'))
        # compare x_vals[:, None] vs e_vals[None, :]
        eq = (x_vals[:, None] == e_vals[None, :])
        # if element slot masked out, force False
        eq = tl.where(e_mask[None, :], eq, False)
        hit = hit | tl.max(eq.to(tl.int1), axis=1)

    tl.store(out_ptr + offs, hit.to(tl.int8), mask=x_mask)


@triton.jit
def _any_reduce_kernel(buf_ptr, res_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    vals = tl.load(buf_ptr + offs, mask=mask, other=0)
    local = tl.max(vals.to(tl.int8), axis=0)
    tl.atomic_max(res_ptr, local)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()

    def forward(self, x, elements):
        dev = x.device
        x_flat = x.reshape(-1)
        n_elem_x = x_flat.numel()
        n_elem = elements.numel()

        # Phase 1: per-element isin -> int8 buffer
        per_elem = torch.empty(n_elem_x, device=dev, dtype=torch.int8)

        BLOCK_SIZE = 128
        # choose ELEM_BLOCK to keep 2D tile manageable
        ELEM_BLOCK = 64
        grid1 = (triton.cdiv(n_elem_x, BLOCK_SIZE),)
        _isin_per_elem_kernel[grid1](
            x_flat, elements, per_elem,
            n_elem,
            BLOCK_SIZE=BLOCK_SIZE,
            ELEM_BLOCK=ELEM_BLOCK,
        )

        # Phase 2: reduce to scalar via atomic_max into a single int8 cell
        res = torch.zeros(1, device=dev, dtype=torch.int8)
        RBLOCK = 1024
        grid2 = (triton.cdiv(n_elem_x, RBLOCK),)
        _any_reduce_kernel[grid2](per_elem, res, n_elem_x, BLOCK_SIZE=RBLOCK)

        out_bool = res.to(torch.bool)
        return out_bool.reshape(())
