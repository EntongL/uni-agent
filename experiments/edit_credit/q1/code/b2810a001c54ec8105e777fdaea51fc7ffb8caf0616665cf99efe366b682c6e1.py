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
    R, M, L,
    BLOCK_M: tl.constexpr,   # pow2 >= M
    BLOCK_L: tl.constexpr,   # pow2 >= L
    BLOCK_R: tl.constexpr,   # pow2 >= R
    BLOCK_RM: tl.constexpr,  # pow2 >= R*M
):
    pid = tl.program_id(0)
    l = pid % L
    b = pid // L

    # x [B, R, M, L] contiguous: element (b, i, m, l) at (b*(R*M) + i*M + m)*L + l
    # y [B, 2R, M, L] contiguous: element (b, j, m, l) at (b*(2R*M) + j*M + m)*L + l
    x_base = x_ptr + b * (R * M * L) + l
    y_base = y_ptr + b * (2 * R * M * L) + l

    m = tl.arange(0, BLOCK_M)
    r = tl.arange(0, BLOCK_R)
    rm = tl.arange(0, BLOCK_RM)

    # repeat_interleave along dim=1 (repeat R): rep[j] = x[b, j//R, m, l]
    src_i = rm // R
    xrow = tl.load(x_base + src_i * M + m)                       # [RM, M]
    rep = tl.sort(xrow, axis=0)                                  # ascending along dim1

    tl.store(y_base + rm[:, None] * M + m[None, :], rep)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        R = self.repeat_interleave_repeats
        B, R_, M, L = x.shape
        y = torch.empty((B, 2 * R, M, L), device=x.device, dtype=x.dtype)
        BM = _next_pow2(M)
        BL = _next_pow2(L)
        BR = _next_pow2(R)
        BRM = _next_pow2(R * M)
        _repeat_interleave_sort_kernel[(B * L,)](
            x, y, R, M, L,
            BLOCK_M=BM, BLOCK_L=BL, BLOCK_R=BR, BLOCK_RM=BRM,
        )
        return y
