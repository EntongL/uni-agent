import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_1d(X_ptr, OUT_ptr,
                       d0, d1, d2, d3, sq_dim,
                       ELEM_CNT,
                       BLOCK_SIZE: tl.constexpr):
    # 1D flattened approach: load all elements, compute squeezed flat index arithmetically
    # For input (d0,d1,d2,d3) contiguous, flat element at position p has:
    #   i3 = p % d3
    #   i2 = (p // d3) % d2
    #   i1 = (p // (d2*d3)) % d1
    #   i0 = p // (d1*d2*d3)
    #
    # Squeezed flat index depends on sq_dim:
    #   sq_dim=0: i1*(d2*d3) + i2*d3 + i3
    #   sq_dim=1: i0*(d2*d3) + i2*d3 + i3
    #   sq_dim=2: i0*(d1*d3) + i1*d3 + i3
    #   sq_dim=3: i0*(d1*d2) + i1*d2 + i2

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < ELEM_CNT

    # Load values (1D contiguous)
    vals = tl.load(X_ptr + offs, mask=mask, other=float('-inf'))

    # Decompose flat index into 4D coordinates
    i3 = offs % d3
    i2 = (offs // d3) % d2
    i1 = (offs // (d2 * d3)) % d1
    i0 = offs // (d1 * d2 * d3)

    # Compute squeezed flat index
    if sq_dim == 0:
        sq_idx = i1 * (d2 * d3) + i2 * d3 + i3
    elif sq_dim == 1:
        sq_idx = i0 * (d2 * d3) + i2 * d3 + i3
    elif sq_dim == 2:
        sq_idx = i0 * (d1 * d3) + i1 * d3 + i3
    else:
        sq_idx = i0 * (d1 * d2) + i1 * d2 + i2

    # Find max value
    vmax = tl.max(tl.where(mask, vals, float('-inf')), axis=0)

    # Find first position (min sq_idx) where vals == vmax
    is_max = (vals == vmax) & mask
    large = ELEM_CNT + BLOCK_SIZE
    cand = tl.where(is_max, sq_idx, large)
    result = tl.min(cand, axis=0)

    tl.store(OUT_ptr, result.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        d0, d1, d2, d3 = x.shape
        sq = self.squeeze_dims
        if isinstance(sq, (tuple, list)):
            sq = int(sq[0]) if len(sq) == 1 else int(sq)
        sq = int(sq)

        total = d0 * d1 * d2 * d3
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(total)

        _squeeze_argmax_1d[(1,)](
            x, out,
            d0, d1, d2, d3, sq,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
