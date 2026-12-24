import torch
import triton
import triton.language as tl


@triton.jit
def _to_row_kernel(X, XT, S0, S1, S2, R, D):
    pid = tl.program_id(0)
    off = tl.arange(0, D)
    src = pid * S2 + off
    val = tl.load(X + src)
    b = pid // (R * D)
    rd = pid % (R * D)
    r = rd // D
    dd = rd % D
    dst = ((b * R + r) * D + dd) * S1 + S0
    tl.store(XT + dst, val)


@triton.jit
def _repeat_interleave_kernel(X, Y, r, L, D):
    pid = tl.program_id(0)
    off = tl.arange(0, L)
    xidx = (pid * L + off) // r
    yidx = (pid * L + off) % r
    val = tl.load(X + xidx * D + yidx)
    tl.store(Y + pid * L + off, val)


@triton.jit
def _bitonic_merge_kernel(V, N, L, D):
    pid = tl.program_id(0)
    off = tl.arange(0, L)
    vals = tl.load(V + pid * L + off)
    for k in tl.static_range(1, 8):
        ksz = 1 << k
        for ks in tl.static_range(ks, L, 2 * ksz):
            base = (pid * L + off) // ksz
            within = (pid * L + off) % ksz
            swapmask = ((within >> (k - 1)) & 1) == 0
            p2 = (base * ksz + ((within & (ks - 1)) ^ (ks // 2))) * D + pid
            other = tl.load(V + p2)
            newv = tl.where(swapmask, tl.minimum(vals, other), tl.maximum(vals, other))
            tl.store(V + pid * L + off, newv)
            vals = newv
    tl.store(V + pid * L + off, vals)


def _next_pow2(x):
    if x <= 1:
        return 1
    p = 1
    while p < x:
        p *= 2
    return p


def _prod(seq):
    v = 1
    for a in seq:
        v *= int(a)
    return v


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = int(repeat_interleave_repeats)
        self.sort_dim = int(sort_dim)
        self.sort_stable = bool(sort_stable)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        ndim = x.dim()
        r = self.repeat_interleave_repeats
        dim = self.sort_dim % ndim
        shape = list(x.shape)
        R = shape[dim]
        L = R * r
        Rpow = _next_pow2(R)
        Lpow = _next_pow2(L)

        # Permute so the sorted dim becomes contiguous:
        # perm[i] = (i+1)%ndim if i<dim else i-1.
        perm = [(i + 1) % ndim if i < dim else i - 1 for i in range(ndim)]
        xperm = x.permute(perm)
        xperm_c = xperm.contiguous()
        xperm_s = list(xperm_c.stride())
        S0, S1, S2 = xperm_s[0], xperm_s[1], xperm_s[2]
        D = _prod(shape[dim + 1:])

        M = R * _prod(shape[:dim]) * _prod(shape[dim + 1:])
        N = L * M
        xrow = torch.empty((M, R, D), device=dev, dtype=x.dtype)
        yrow = torch.empty((M, L, D), device=dev, dtype=x.dtype)

        _to_row_kernel[(N,)](xperm_c, xrow, S0, S1, S2, R, D)
        _repeat_interleave_kernel[(M,)](xrow, yrow, r, L, D)
        if L > 1:
            _bitonic_merge_kernel[(N,)](yrow, N, L, D)

        out = yrow.reshape(_prod(shape[:dim]), L, _prod(shape[dim + 1:]))
        outp = list(out.shape)
        outp.insert(dim, Rpow)
        out = out.reshape(outp)
        outp2 = list(out.shape)
        outp2.insert(dim + 1, Lpow)
        out = out.reshape(outp2)
        out = out.transpose(dim, dim + 1).contiguous()
        return out
