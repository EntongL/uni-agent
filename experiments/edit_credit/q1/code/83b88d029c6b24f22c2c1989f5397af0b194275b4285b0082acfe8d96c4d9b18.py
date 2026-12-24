import torch
import triton
import triton.language as tl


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


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = int(repeat_interleave_repeats)
        self.sort_dim = int(sort_dim)
        self.sort_stable = bool(sort_stable)

    def forward(self, x):
        dev = x.device
        x = x.contiguous()
        ndim = x.dim()
        r = self.repeat_interleave_repeats
        dim = self.sort_dim % ndim
        xshape = list(x.shape)
        R = xshape[dim]
        L = R * r
        B = 1
        for d in xshape[:dim]:
            B *= d
        for d in xshape[dim + 1:]:
            B *= d
        D = B  # contiguous block size per sort-row
        M = B * R
        N = B * L
        out = torch.empty((B, L, D), device=dev, dtype=x.dtype)
        xrow = x.view(B, R, D)
        yrow = out.view(B, L, D)
        _repeat_interleave_kernel[(M,)](xrow, yrow, r, L, D)
        if L > 1:
            _bitonic_merge_kernel[(N,)](yrow, N, L, D)
        out = out.view(B, L, D)
        if dim == 0:
            out = out.reshape([L] + xshape[dim + 1:])
        elif dim == ndim - 1:
            out = out.reshape(xshape[:dim] + [L])
        else:
            out = out.reshape(xshape[:dim] + [L] + xshape[dim + 1:])
        return out
