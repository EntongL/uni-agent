import torch
import triton
import triton.language as tl


@triton.jit
def _sort_gather_add_kernel(X, ADDEND, OUT, N, NP2, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask)
    # bitonic sort ascending over NP2 elements (BLOCK_SIZE is power of 2)
    x = _bitonic_sort_asc(x, BLOCK_SIZE)
    res = x + ADDEND
    tl.store(OUT + base + offs, res, mask=mask)


@triton.jit
def _bitonic_sort_asc(x, N: tl.constexpr):
    # iterative bitonic sort over power-of-two length N, ascending final order
    # stage sizes: 2,4,8,...,N
    stage = 2
    while stage <= N:
        # within stage, sub-stages k = stage/2, stage/4, ..., 1
        k = stage // 2
        while k >= 1:
            # bitonic merge network step with block size k
            # for each element compute partner and direction
            idx = tl.arange(0, N)
            # group id within stage
            # bit-reversal based direction
            # partner offset
            partner = idx ^ k
            # direction: ascending if ((idx // (2*k)) % 2 == 0)
            direction = (idx // (2 * k)) % 2
            x_other = _gather_shift(x, partner, N)
            # where direction==0 ascending: min at lower index
            # ascending means lower-index position should get min
            is_lower = idx < partner
            a = tl.where(is_lower, x, x_other)
            b = tl.where(is_lower, x_other, x)
            lo = tl.minimum(a, b)
            hi = tl.maximum(a, b)
            # if direction==1, reverse (descending in that sub-block)
            lo = tl.where(direction == 1, hi, lo)
            hi = tl.where(direction == 1, lo, hi)
            # write back: position idx gets lo if is_lower else hi
            x = tl.where(is_lower, lo, hi)
            k = k // 2
        stage = stage * 2
    return x


@triton.jit
def _gather_shift(x, partner, N: tl.constexpr):
    # cannot index a register tensor arbitrarily in triton; use sum-of-onehot trick
    # x is a 1D block tensor of length N (power of two). Build gather via one-hot matmul.
    # partner is a tensor of length N.
    # onehot[i, j] = (j == partner[i])
    jj = tl.arange(0, N)
    onehot = (jj[None, :] == partner[:, None]).to(x.dtype)
    # x as column
    xcol = x[:, None]  # N x 1
    # result[i] = sum_j onehot[i,j] * x[j]
    res = tl.sum(onehot * xcol, axis=1)
    return res


def _next_pow2(n):
    p = 1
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
        Np2 = _next_pow2(N)
        # number of vectors: for 1D input, 1 vector
        # handle arbitrary leading dims: total elements / N
        total = x.numel()
        nvec = total // N
        BLOCK_SIZE = triton.next_power_of_2(max(Np2, 2))
        # launch one program per vector
        grid = (nvec,)
        _sort_gather_add_kernel[grid](x, self.addend, out, N, Np2, BLOCK_SIZE=BLOCK_SIZE)
        return out
