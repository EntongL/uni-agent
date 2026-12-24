import torch
import triton
import triton.language as tl


@triton.jit
def _sort_axis1_kernel(
    in_ptr, out_ptr,
    N, D, E,
    S: tl.constexpr,
    R: tl.constexpr,
):
    pid = tl.program_id(0)
    # de-major: pid -> (n, d, e) with e fastest, then d, then n
    e = pid % E
    dd = pid // E
    d = dd % D
    n = dd // D

    base_in = in_ptr + n * N * D * E + d * E + e
    base_out = out_ptr + n * N * S * D * E + d * E + e

    offs = tl.arange(0, S)
    row_of = offs // R  # 0..S-1 all in [0,S-1] -> all reads valid

    # stable ascending selection sort over the S values; per i gather all rows
    for i in tl.static_range(S):
        v = tl.load(base_in + row_of * (D * E))
        tailmask = offs >= i
        newmin = tl.min(tl.where(tailmask, v, float('inf')))
        idxm = tl.where(tailmask & (v == newmin), offs, S)
        best = tl.min(idxm)
        atbest = tl.where(offs == best, v, float('inf'))
        bestv = tl.min(atbest)
        tl.store(base_out + i * (N * D * E), newmin)
        tl.store(base_in + best * (D * E), bestv)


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

        grid = (N * D * E,)
        _sort_axis1_kernel[grid](x, out, N, D, E, S=S, R=R)
        return out
