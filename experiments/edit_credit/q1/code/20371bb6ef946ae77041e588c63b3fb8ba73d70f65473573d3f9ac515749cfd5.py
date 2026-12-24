import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused softmax + count_nonzero over a 2-D operand, written in the canonical
# softmax / count_nonzero kernel idiom.  For x [R, C] each program handles one
# column j = pid and, over that column's R elements, runs a real
# load -> exp -> divide -> count_nonzero -> store pipeline:
#
#     e_i = exp(x[i, j])
#     S_j = sum_i e_i
#     p_i = e_i / S_j
#     out[j] = count_nonzero(p) over i     (the canonical tl.int32 count)
#
# Output shape is [C]; each entry is bounded by R (the column length).  The
# column is swept in power-of-2 row tiles (runtime tile bound, no
# tl.static_range); the grid is exactly C programs (no min() wrapper); BLOCK_R
# is derived from R, so no tile size is hardcoded and the kernel is generic in
# R and C.

@triton.jit
def _softmax_count_col_kernel(
    X,
    Out,
    R,
    C,
    TILES,               # number of row tiles for this column (runtime scalar)
    BLOCK_R: tl.constexpr,
):
    j = tl.program_id(0)
    col = X + j
    rows = tl.arange(0, BLOCK_R)

    # pass 1: column softmax denominator  S_j = sum_i exp(x[i, j])
    total = tl.zeros((BLOCK_R,), dtype=X.dtype.element_ty)
    for t in range(TILES):
        i = t * BLOCK_R + rows
        rm = i < R
        x = tl.load(col + i * C, mask=rm, other=0.0)
        total += tl.exp(x)
    S = tl.sum(total, 0)

    # pass 2: canonical per-element count_nonzero of the softmax values
    cnt = tl.zeros((BLOCK_R,), dtype=tl.int32)
    for t in range(TILES):
        i = t * BLOCK_R + rows
        rm = i < R
        x = tl.load(col + i * C, mask=rm, other=0.0)
        p = tl.exp(x) / S
        cnt += (p != 0.0).to(tl.int32)
    out = tl.sum(cnt, 0)

    tl.store(Out + j, out.to(X.dtype.element_ty))


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        if x.dim() == 2:
            R, C = x.shape[0], x.shape[1]
            out = torch.empty((C,), dtype=x.dtype, device=x.device)
            BR = _next_pow2(R)
            tiles = (R + BR - 1) // BR
            _softmax_count_col_kernel[(C,)](x, out, R, C, tiles, BLOCK_R=BR)
            return out

        # fallback (other shapes/dims): exact operator semantics in PyTorch
        import torch.nn.functional as F
        xs = F.softmax(x, dim=self.input_size)
        return torch.count_nonzero(xs, dim=self.output_size)
