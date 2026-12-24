import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr,
    N,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
):
    # One program per output column j. N == BLOCK, a power of two.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    col = tl.load(x_ptr + rows * N + j)

    # Bitonic sort ascending. Compare-exchange over pairs (i, i^stride).
    k = 2
    while k <= BLOCK:
        stride = k // 2
        while stride >= 1:
            partner = rows ^ stride
            onehot = (rows[None, :] == partner[:, None])
            b = tl.sum(tl.where(onehot, col[None, :], 0.0), axis=1)
            a = col
            asc = ((rows // k) % 2) == 0
            mn = tl.minimum(a, b)
            mx = tl.maximum(a, b)
            i_is_lower = rows < partner
            col = tl.where(i_is_lower, tl.where(asc, mn, mx),
                           tl.where(asc, mx, mn))
            stride = stride // 2
        k = k * 2

    # Write output: out[i*R + r, j] = col[i]
    # t in [0, BLOCK*R); source index = t // R
    t = tl.arange(0, BLOCK * R)
    # onehot2[i, t] = (i == t // R), shape (BLOCK, BLOCK*R)
    onehot2 = (rows[:, None] == (t[None, :] // R))
    outcol = tl.sum(tl.where(onehot2, col[:, None], 0.0), axis=0)
    tl.store(out_ptr + t * N + j, outcol)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = x.shape[1]
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, M), dtype=x.dtype, device=x.device)
        grid = (M,)
        _sort_and_repeat_kernel[grid](
            x, out, N, BLOCK=N, R=R,
            num_warps=4,
        )
        return out
