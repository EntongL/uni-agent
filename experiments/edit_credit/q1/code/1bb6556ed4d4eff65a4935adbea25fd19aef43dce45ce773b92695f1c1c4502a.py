import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, D, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    d = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + r * D + d)
    idx = tl.arange(0, BLOCK_SIZE).to(tl.int32)

    # Stable insertion-sort: rank[i] = # of earlier j (j < i) with
    # (x[j] < x[i]) or (x[j] == x[i]).  Only D scalar rank counters are live.
    rank = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for i in range(1, BLOCK_SIZE):
        xi = tl.sum(tl.where(idx == i, x, 0.0))
        jmask = idx < i
        lt_i = tl.sum(tl.where(jmask & (x < xi), 1, 0))
        le_i = tl.sum(tl.where(jmask & (x == xi), 1, 0))
        rank = rank + (lt_i + le_i) * (idx == i)

    # stable gather of the index k whose rank equals column r
    onehot = (rank == r).to(tl.int32)
    sorted_idx = tl.max(idx * onehot, 0)

    v = tl.sin(sorted_idx.to(tl.float32))
    tl.store(OUT + r * D + d, v)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        D = x.shape[self.input_size]
        rows = x.numel() // D
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(D)
        _argsort_sin_kernel[(rows,)](x, out, D, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(shape)
