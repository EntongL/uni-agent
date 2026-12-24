import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(x_ptr, elem_ptr, out_ptr, total_x, ELEM_N: tl.constexpr, BLOCK_X: tl.constexpr):
    # Load all elements (ELEM_N is power of 2)
    eidx = tl.arange(0, ELEM_N)
    elems = tl.load(elem_ptr + eidx)

    found = tl.zeros((), dtype=tl.int1)

    for start in range(0, total_x, BLOCK_X):
        offs = start + tl.arange(0, BLOCK_X)
        mask = offs < total_x
        x_tile = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # (BLOCK_X, ELEM_N) comparison
        cmp_mat = x_tile[:, None] == elems[None, :]
        # reduce over elements axis -> (BLOCK_X,)
        per_x = tl.max(cmp_mat.to(tl.int8), axis=1)
        # reduce over x axis
        tile_hit = tl.max(per_x.to(tl.int1))
        found = found | tile_hit

    tl.store(out_ptr, found)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x_2d = x.reshape(-1)
        total_x = x_2d.numel()
        elem_n = elements.numel()

        # elem_n must be power of 2 for tl.arange; pad if needed
        # 128 is already power of 2
        # For general safety, round up to next power of 2
        import math
        epow2 = 1
        while epow2 < elem_n:
            epow2 *= 2

        # If elem_n is not power of 2, we need masking on elements axis.
        # For this episode elem_n=128 which is power of 2.
        # Handle general case: use a padded element buffer.
        if epow2 != elem_n:
            # pad elements with NaN so they never match
            padded = torch.full((epow2,), float('nan'), device=elements.device, dtype=elements.dtype)
            padded[:elem_n] = elements
            elems_arg = padded
        else:
            elems_arg = elements

        out = torch.empty((), dtype=torch.bool, device=x.device)

        BLOCK_X = 256
        _isin_any_kernel[(1,)](
            x_2d, elems_arg, out,
            total_x,
            ELEM_N=epow2,
            BLOCK_X=BLOCK_X,
        )
        return out
