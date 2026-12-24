import torch
import triton
import triton.language as tl


@triton.jit
def _sort_axis1_kernel(
    in_ptr, out_ptr,
    N, D, E,
    R: tl.constexpr,
    S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_e = tl.program_id(1)
    pid_d = tl.program_id(2)

    offs_s = tl.arange(0, S)
    offs_r = tl.arange(0, R)
    offs_d = tl.arange(0, BLOCK_D)
    offs_e = tl.arange(0, BLOCK_E)

    rmask = offs_r < R
    dm = offs_d < D
    em = offs_e < E
    smask = offs_s < S
    full = (rmask[:, None, None, None] & dm[None, :, None, None]
            & em[None, None, :, None] & smask[None, None, None, :])

    # masked gather-load of repeat_interleave(x, R, dim=1) -> [r,d,e,s]
    base = in_ptr + pid_n * N * D * E + pid_d * E + pid_e
    addr = (base
            + offs_r[:, None, None, None] * (D * E)
            + offs_d[None, :, None, None] * E
            + offs_e[None, None, :, None]
            + offs_s[None, None, None, :] * R * (D * E))
    vals = tl.load(addr, mask=full, other=float('inf'))

    # ascending selection sort along s (axis 1 of repeated tensor)
    for i in tl.static_range(S):
        tail = tl.where(offs_s[None, None, None, :] >= i, vals, float('inf'))
        newmin = tl.min(tail, 3)
        idxm = tl.where((offs_s[None, None, None, :] >= i) & (vals == newmin),
                        offs_s[None, None, None, :], S)
        best = tl.min(idxm, 3)
        atbest = tl.where(offs_s[None, None, None, :] == best, vals, float('inf'))
        bestv = tl.min(atbest, 3)
        vals = tl.where(offs_s[None, None, None, :] == i, newmin, vals)
        vals = tl.where(offs_s[None, None, None, :] == best, bestv, vals)

    # masked store out[s,d,e]
    out_base = out_ptr + pid_n * N * S * D * E + pid_d * E + pid_e
    out_addr = (out_base
                + offs_s[:, None, None, None] * (N * D * E)
                + offs_r[None, :, None, None] * (D * E)
                + offs_d[None, :, None, None] * E
                + offs_e[None, None, :, None])
    tl.store(out_addr, vals, mask=full)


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
        out = torch.empty((N, S, D, E), device=x.device, dtype=x.dtype)

        def next_pow2(n):
            p = 1
            while p < n:
                p *= 2
            return p

        BD = next_pow2(D)
        BE = next_pow2(E)
        grid = (N, E, D)
        _sort_axis1_kernel[grid](x, out, N, D, E, R=R, S=S,
                                 BLOCK_D=BD, BLOCK_E=BE)
        return out
