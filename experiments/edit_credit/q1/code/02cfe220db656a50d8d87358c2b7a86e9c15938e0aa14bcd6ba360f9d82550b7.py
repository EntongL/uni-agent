import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(x_ptr, elem_ptr, res_ptr,
                     n_elem_x, n_elem,
                     X_BLOCK: tl.constexpr,
                     ELEM_BLOCK: tl.constexpr):
    # Single program computes the global OR of isin(x, elements).
    # Keep 2D comparison tiles small to avoid local-memory overflow.
    any_hit = tl.zeros((1,), dtype=tl.int8)

    for x_start in tl.range(0, n_elem_x, X_BLOCK):
        x_offs = x_start + tl.arange(0, X_BLOCK)
        x_mask = x_offs < n_elem_x
        x_vals = tl.load(x_ptr + x_offs, mask=x_mask, other=float('nan'))

        tile_hit = tl.zeros((X_BLOCK,), dtype=tl.int1)
        for e_start in tl.range(0, n_elem, ELEM_BLOCK):
            e_offs = e_start + tl.arange(0, ELEM_BLOCK)
            e_mask = e_offs < n_elem
            e_vals = tl.load(elem_ptr + e_offs, mask=e_mask, other=float('nan'))
            eq = (x_vals[:, None] == e_vals[None, :])
            eq = tl.where(e_mask[None, :], eq, False)
            tile_hit = tile_hit | tl.max(eq.to(tl.int1), axis=1)

        any_hit = any_hit + tl.max(tile_hit.to(tl.int8), axis=0)

    scalar_hit = tl.max(any_hit, axis=0)
    tl.store(res_ptr, scalar_hit)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()

    def forward(self, x, elements):
        dev = x.device
        x_flat = x.reshape(-1)
        n_elem_x = x_flat.numel()
        n_elem = elements.numel()

        res = torch.zeros(1, device=dev, dtype=torch.int8)

        X_BLOCK = 64
        ELEM_BLOCK = 64

        grid = (1,)
        _isin_any_kernel[grid](
            x_flat, elements, res,
            n_elem_x, n_elem,
            X_BLOCK=X_BLOCK,
            ELEM_BLOCK=ELEM_BLOCK,
        )

        out_bool = res.to(torch.bool)
        return out_bool.reshape(())
