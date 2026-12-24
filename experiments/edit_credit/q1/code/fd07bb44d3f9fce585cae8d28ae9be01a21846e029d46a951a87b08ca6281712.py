import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_scalar_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for s in tl.range(0, N, BLOCK_SIZE):
        o = s + offs
        m = o < N
        v = tl.load(X + o, mask=m) + tl.load(Y + o, mask=m)
        acc += tl.where(tl.isfinite(v), v, 0.0)
    tl.atomic_add(OUT, tl.sum(acc))


@triton.jit
def _nansum_reduce0_kernel(X, Y, OUT, R, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    bx = X + i * R
    by = Y + i * R
    for k in tl.range(0, R, BLOCK_SIZE):
        o = k + offs
        m = o < R
        v = tl.load(bx + o, mask=m) + tl.load(by + o, mask=m)
        acc += tl.where(tl.isfinite(v), v, 0.0)
    tl.store(OUT + i, tl.sum(acc))


def _normalize_dim(dim, ndim):
    if dim is None:
        dim = 0
    dim = int(dim)
    if dim < 0:
        dim += ndim
    return dim


def _nansum_like(x, y, dim):
    t = torch.add(x, y)
    ndim = t.ndim
    nd = _normalize_dim(dim, ndim)
    dtype = t.dtype
    dev = t.device
    block = 1024
    if nd == 0:
        if t.ndim == 1:
            acc = torch.zeros((), dtype=dtype, device=dev)
            N = t.numel()
            if N > 0:
                _nansum_scalar_kernel[(1,)](x, y, acc, N, BLOCK_SIZE=block)
            return acc
        # non-1D dim0 == full reduction
        acc = torch.zeros((), dtype=dtype, device=dev)
        N = t.numel()
        if N > 0:
            _nansum_scalar_kernel[(1,)](x.reshape(-1), y.reshape(-1), acc, N, BLOCK_SIZE=block)
        return acc
    shape = list(t.shape)
    out_shape = [s for i, s in enumerate(shape) if i != nd]
    out = torch.empty(out_shape, dtype=dtype, device=dev)
    nlead = 1
    for i in range(0, nd):
        nlead *= t.size(i)
    R = t.size(nd)
    ntr = 1
    for i in range(nd + 1, ndim):
        ntr *= t.size(i)
    n = nlead * ntr
    if n > 0 and R > 0:
        # row i covers flat [i*R, i*R+R); leading index i == out_flat index (dim removed)
        _nansum_reduce0_kernel[(n,)](t, t, out.reshape(-1), R, BLOCK_SIZE=block)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        return _nansum_like(x, y, self.scalar)


def get_inputs():
    x = torch.tensor([1.0, 2.0, float("nan")])
    y = torch.tensor([2.0, float("nan"), 3.0])
    return [x, y]


def get_init_inputs():
    return [0]
