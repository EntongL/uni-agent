import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N

    x = tl.load(X + row * N + offs_n, mask=mask, other=float("inf"))
    x2 = x.to(tl.float32)
    pos2 = offs_n.to(tl.float32)

    # Stable ascending rank of each element:
    # rank[i] = # { j : (x[j] < x[i]) or (x[j] == x[i] and j < i) }
    rank = tl.zeros((BLOCK_N,), tl.int32)
    for j in range(0, BLOCK_N):
        xj = tl.where(offs_n == j, x2, 0.0)
        posj = tl.where(offs_n == j, pos2, 0.0)
        rank = rank + tl.sum(((xj < x2) | ((xj == x2) & (posj < pos2))).to(tl.int32))

    out = tl.sin(rank.to(tl.float32))
    tl.store(OUT + row * N + offs_n, out.to(OUT.dtype.element_ty), mask=mask)


def _launch(x):
    x = x.contiguous()
    B, N = x.shape
    out = torch.empty_like(x)
    BLOCK_N = triton.next_power_of_2(N)
    _argsort_sin_kernel[(B,)](x, out, N, BLOCK_N=BLOCK_N)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        return _launch(x)
