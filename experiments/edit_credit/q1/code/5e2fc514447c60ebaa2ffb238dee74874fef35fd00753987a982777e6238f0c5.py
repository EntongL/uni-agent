import torch
import triton
import triton.language as tl


@triton.jit
def _ris_k(xp, yp, P: tl.constexpr, S: tl.constexpr, R: tl.constexpr,
           S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr, S4: tl.constexpr,
           N: tl.constexpr):
    i = tl.program_id(0)
    s1 = i // (S2 * S3 * S4)
    i = i - s1 * (S2 * S3 * S4)
    s2 = i // (S3 * S4)
    i = i - s2 * (S3 * S4)
    s3 = i // S4
    s4 = i - s3 * S4
    base_in = ((s1 * S2 + s2) * S3 + s3) * S4
    off = tl.arange(0, P)
    vals = tl.load(xp + base_in + off, mask=off < S, other=float("inf"))
    vals = tl.sort(vals)
    pos = tl.arange(0, N)
    src = pos // R
    tl.store(yp + base_in * R + pos, vals[src])


def _next_pow2(n):
    r = 1
    while r < n:
        r = r * 2
    return r


def _pows(n):
    return {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}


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
        P = _next_pow2(N)

        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        n_lines = S1 * S2 * S3 * S4
        common = dict(S=S, R=R, S1=S1, S2=S2, S3=S3, S4=S4, N=N)
        if P in _pows(N):
            _ris_k[(n_lines,)](x, out, P, **common)
        else:
            out = torch.repeat_interleave(x, R, dim=dim)
            out, _ = torch.sort(out, dim=dim, stable=self.sort_stable)
            return out
        if dim != nd - 1:
            out = out.contiguous()
        return out
