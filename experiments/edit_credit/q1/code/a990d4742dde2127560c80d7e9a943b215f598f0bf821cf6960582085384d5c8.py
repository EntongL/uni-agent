import torch
import triton
import triton.language as tl


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


@triton.jit
def _repeat_interleave_sort_kernel(
    x_ptr, y_ptr,
    R,            # repeat_interleave repeats
    S,            # original size along sort dim (dim=1)
    L,            # last dim N
    BLOCK_S: tl.constexpr,   # pow2 >= S
    BLOCK_R: tl.constexpr,   # pow2 >= R
    BLOCK_L: tl.constexpr,   # pow2 >= L
    BLOCK_SR: tl.constexpr,  # pow2 >= S*R
):
    pid = tl.program_id(0)
    b = pid % L
    a = pid // L

    # x [B, S, L] contiguous: row (a, s) base = a*(S*L) + s*L
    # y [B, S*R, L] contiguous: row (a, j) base = a*(S*R*L) + j*L
    x_base = x_ptr + a * (S * L) + b
    y_base = y_ptr + a * (S * R * L) + b

    s = tl.arange(0, BLOCK_S)
    r = tl.arange(0, BLOCK_R)
    sr = tl.arange(0, BLOCK_SR)

    # gather x[a, s, b] -> [S, 1]
    xg = tl.load(x_base + s[:, None] * L)                      # [S, 1]
    xr = tl.broadcast_to(xg, (BLOCK_S, BLOCK_R))               # [S, R]
    xr_flat = tl.reshape(xr, (BLOCK_SR,))                      # [S*R]  (j//R)

    # replicate along dim=1: rep[j] = x[a, j//R, b] when j//R < S else 0
    rep = tl.where((sr // R) < BLOCK_S, xr_flat, 0.0)          # [S*R]
    rep = tl.sort(rep)                                         # ascending

    # scatter back to y rows [a, 0..S*R-1, b]
    tl.store(y_base + sr * L, rep)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        R = self.repeat_interleave_repeats
        S = x.shape[1]
        B = x.shape[0]
        L = x.shape[2]
        out_shape = (B, S * R, L)
        y = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        BS = _next_pow2(S)
        BR = _next_pow2(R)
        BL = _next_pow2(L)
        BSR = _next_pow2(S * R)
        grid = (B * L,)
        _repeat_interleave_sort_kernel[grid](
            x, y, R, S, L,
            BLOCK_S=BS, BLOCK_R=BR, BLOCK_L=BL, BLOCK_SR=BSR,
        )
        return y
