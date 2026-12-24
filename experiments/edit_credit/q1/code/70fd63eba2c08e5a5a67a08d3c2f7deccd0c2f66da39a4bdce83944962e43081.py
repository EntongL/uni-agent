import torch
import triton
import triton.language as tl


@triton.jit
def _bitonic_merge_step(x, k, N: tl.constexpr):
    idx = tl.arange(0, N)
    partner = idx ^ k
    direction = (idx // (2 * k)) % 2
    # gather x[partner] via one-hot
    jj = tl.arange(0, N)
    onehot = (jj[None, :] == partner[:, None]).to(x.dtype)
    xcol = x[:, None]
    x_other = tl.sum(onehot * xcol, axis=1)
    is_lower = idx < partner
    a = tl.where(is_lower, x, x_other)
    b = tl.where(is_lower, x_other, x)
    lo = tl.minimum(a, b)
    hi = tl.maximum(a, b)
    lo = tl.where(direction == 1, hi, lo)
    hi = tl.where(direction == 1, lo, hi)
    x = tl.where(is_lower, lo, hi)
    return x


@triton.jit
def _bitonic_sort_asc(x, N: tl.constexpr):
    stage = 2
    while stage <= N:
        k = stage // 2
        while k >= 1:
            x = _bitonic_merge_step(x, k, N)
            k = k // 2
        stage = stage * 2
    return x


@triton.jit
def _sort_gather_add_kernel(X, ADDEND, OUT, N, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask)
    addend_val = tl.load(ADDEND)
    x = _bitonic_sort_asc(x, BLOCK_SIZE)
    res = x + addend_val
    tl.store(OUT + base + offs, res, mask=mask)


def _next_pow2(n):
    p = 2
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))

    def forward(self, x):
        N = self.vector_size
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        nvec = total // N
        BLOCK_SIZE = _next_pow2(N)
        grid = (nvec,)
        _sort_gather_add_kernel[grid](x, self.addend, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
