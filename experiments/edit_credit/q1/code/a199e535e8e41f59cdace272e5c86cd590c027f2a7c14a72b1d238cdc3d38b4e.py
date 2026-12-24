import torch
import triton
import triton.language as tl


@triton.jit
def _compare_and_swap(x, flip, r: tl.constexpr, n_dims: tl.constexpr):
    # x: [n_outer, 2, r]; flip broadcast [n_outer,2,r]; returns [n_outer,2,r]
    lo = tl.minimum(x[0], x[1])
    hi = tl.maximum(x[0], x[1])
    asc = (flip[0] + flip[1]) % 2 == 0
    res_lo = tl.where(asc, lo, hi)
    res_hi = tl.where(asc, hi, lo)
    rdim: tl.constexpr = x.shape[-1]
    rdim_off = tl.arange(0, rdim)
    return tl.where(rdim_off[None, None, :] < r, res_lo[:, None, :], res_hi[:, None, :])


@triton.jit
def _bitonic_merge(x, stage: tl.constexpr, order: tl.constexpr, n_dims: tl.constexpr):
    n_outer: tl.constexpr = x.numel >> n_dims
    for i in tl.static_range(stage):
        x = _compare_and_swap(x, order, i + (n_dims - stage), n_dims)
    return x


@triton.jit
def _ris_k(xp, yp,
           S: tl.constexpr, R: tl.constexpr,
           S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr, S4: tl.constexpr,
           D: tl.constexpr):
    i = tl.program_id(0)
    s1 = i // (S2 * S3 * S4)
    i = i - s1 * (S2 * S3 * S4)
    s2 = i // (S3 * S4)
    i = i - s2 * (S3 * S4)
    s3 = i // S4
    s4 = i - s3 * S4
    line = ((s1 * S2 + s2) * S3 + s3) * S4 + s4

    off = tl.arange(0, 64)
    x = tl.load(xp + line * S + off, mask=off < S, other=float("inf"))
    x = tl.reshape(x, [1, 2, 32])
    x = _bitonic_merge(x, 1, 0, 5)
    x = tl.reshape(x, [2, 2, 16])
    x = _bitonic_merge(x, 2, 0, 5)
    x = tl.reshape(x, [4, 2, 8])
    x = _bitonic_merge(x, 3, 0, 5)
    x = tl.reshape(x, [8, 2, 4])
    x = _bitonic_merge(x, 4, 0, 5)
    x = tl.reshape(x, [16, 2, 2])
    x = _bitonic_merge(x, 5, 0, 5)
    x = tl.reshape(x, [64])

    if D == 0:
        o0 = line * R
        tl.store(yp + (o0 * S2 + s2) * S3 * S4 + s3 * S4 + s4, x[0:32])
        tl.store(yp + (o0 * S2 + s2) * S3 * S4 + s3 * S4 + s4 + S4 * S3 * S2, x[32:64])
    elif D == 1:
        o1 = line * R
        tl.store(yp + (s1 * S3 * S4 + o1 * S4 + s4) * S3 + s3 * S4, x[0:32])
        tl.store(yp + (s1 * S3 * S4 + o1 * S4 + s4) * S3 + s3 * S4 + S4 * S3, x[32:64])
    elif D == 2:
        o2 = line * R
        tl.store(yp + s1 * S2 * S3 * S4 + s2 * S3 * S4 + o2 * S4 + s4, x[0:32])
        tl.store(yp + s1 * S2 * S3 * S4 + s2 * S3 * S4 + o2 * S4 + s4 + S4, x[32:64])
    else:
        o3 = line * R
        tl.store(yp + s1 * S2 * S3 * S4 + s2 * S3 * S4 + s3 * S4 + o3, x[0:32])
        tl.store(yp + s1 * S2 * S3 * S4 + s2 * S3 * S4 + s3 * S4 + o3 + S4, x[32:64])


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

        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        n_lines = S1 * S2 * S3 * S4
        _ris_k[(n_lines,)](x, out, S=S, R=R, S1=S1, S2=S2, S3=S3, S4=S4, D=dim)
        return out
