import torch
import triton
import triton.language as tl


@triton.jit
def _sort_axis1_kernel(
    in_ptr, out_ptr,
    N, D, E, R, NROW,
    S: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_E: tl.constexpr,
    SORT_ITERS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_e = tl.program_id(1)
    pid_d = tl.program_id(2)

    base = in_ptr + pid_n * N * D * E + pid_d * E + pid_e

    offs_s = tl.arange(0, S)
    offs_r = tl.arange(0, BLOCK_R)
    offs_d = tl.arange(0, BLOCK_D)
    offs_e = tl.arange(0, BLOCK_E)

    rmask = offs_r < R
    dm = offs_d < D
    em = offs_e < E
    smask = offs_s < S
    full = (rmask[:, None, None, None] & dm[None, :, None, None]
            & em[None, None, :, None] & smask[None, None, None, :])

    vals = tl.load(base + offs_r[:, None, None, None] * (D * E)
                   + offs_d[None, :, None, None] * E
                   + offs_e[None, None, :, None]
                   + offs_s[None, None, None, :], mask=full, other=float('inf'))

    for _ in tl.static_range(SORT_ITERS):
        v_hi = tl.where(offs_s[:, None, None, None] >= (offs_s[None, :, None, None] + 1), vals, float('inf'))
        newv = tl.minimum(vals, v_hi)
        vals = tl.where(offs_s[None, :, None, None] == 0, vals, newv)

    out_base = out_ptr + pid_n * N * S * D * E + pid_d * E + pid_e
    tl.store(out_base + offs_s[:, None, None, None] * (N * D * E)
             + offs_r[None, :, None, None] * (D * E)
             + offs_d[None, :, None, None] * E
             + offs_e[None, None, :, None],
             vals, mask=full)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        R = self.repeat_interleave_repeats
        S = x.shape[1] * R
        N = x.shape[0]
        D = x.shape[2]
        E = x.shape[3]
        NROW = S * D * E
        out = torch.empty((N, S, D, E), device=x.device, dtype=x.dtype)

        def next_pow2(n):
            p = 1
            while p < n:
                p *= 2
            return p

        BR = next_pow2(R)
        BD = next_pow2(D)
        BE = next_pow2(E)
        SORT_ITERS = S * S // 2

        grid = (N, E, D)
        _sort_axis1_kernel[grid](x, out, N, D, E, R, NROW,
                                 S=S, BLOCK_R=BR, BLOCK_D=BD, BLOCK_E=BE,
                                 SORT_ITERS=SORT_ITERS)
        return out
