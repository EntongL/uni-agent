import torch
import triton
import triton.language as tl


@triton.jit
def _next_pow2(n):
    r = 1
    while r < n:
        r = r * 2
    return r


@triton.jit
def _repeat_interleave_sort_kernel(xp, yp,
                                   S: tl.constexpr, R: tl.constexpr,
                                   S1: tl.constexpr, S2: tl.constexpr,
                                   S3: tl.constexpr, S4: tl.constexpr,
                                   N: tl.constexpr):
    P: tl.constexpr = _next_pow2(N)
    i = tl.program_id(0)
    s1 = i // (S2 * S3 * S4)
    i = i - s1 * (S2 * S3 * S4)
    s2 = i // (S3 * S4)
    i = i - s2 * (S3 * S4)
    s3 = i // S4
    s4 = i - s3 * S4

    base_in = ((s1 * S2 + s2) * S3 + s3) * S4
    off = tl.arange(0, P)
    inmask = off < S
    vals = tl.load(xp + base_in + off, mask=inmask, other=float("inf"))
    vals = tl.sort(vals)
    pos = tl.arange(0, N)
    src = pos // R
    ybase = base_in * R
    tl.store(yp + ybase + pos, vals[src])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_interleave_repeats
        dim = self.sort_dim
        nd = x.dim()
        shape = list(x.shape)
        out_shape = list(shape)
        out_shape[dim] = shape[dim] * R

        S1 = shape[0]
        S2 = shape[1] if nd >= 2 else 1
        S3 = shape[2] if nd >= 3 else 1
        S4 = shape[3] if nd >= 4 else 1
        S = shape[dim]
        N = S * R

        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        n_lines = S1 * S2 * S3 * S4
        _repeat_interleave_sort_kernel[(n_lines,)](x, out, S=S, R=R,
                                                   S1=S1, S2=S2, S3=S3, S4=S4, N=N)
        if dim != nd - 1:
            out = out.contiguous()
        return out
