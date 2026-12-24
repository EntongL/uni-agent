import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, B, N, BLOCK_B: tl.constexpr, BLOCK_N: tl.constexpr):
    # Stable ascending argsort along axis 0 (the batch axis), then sin.
    # rank[i, n] = #{ j : x[j,n] < x[i,n] or (x[j,n] == x[i,n] and j < i) }
    # out[i, n] = sin(rank[i, n])
    offs_b = tl.arange(0, BLOCK_B)
    offs_n = tl.arange(0, BLOCK_N)
    x = tl.load(X + offs_b[:, None] * N + offs_n[None, :])  # [B, N]

    xb = x.to(tl.float32)  # [B, N]
    ib = offs_b[:, None].to(tl.float32)  # [B, 1]

    rank = tl.zeros((BLOCK_B, BLOCK_N), tl.int32)
    for j in range(0, BLOCK_B):
        xb_j = tl.where(offs_b[:, None] == j, xb, 0.0)  # [B, N]
        ib_j = tl.where(offs_b[:, None] == j, ib, 0.0)  # [B, 1]
        gt = (xb_j < xb) | ((xb_j == xb) & (ib_j < ib))
        rank = rank + tl.sum(gt.to(tl.int32), 0)  # [B, N]

    out = tl.sin(rank.to(tl.float32))
    tl.store(OUT + offs_b[:, None] * N + offs_n[None, :], out.to(OUT.dtype.element_ty))


def _launch(x):
    x = x.contiguous()
    B, N = x.shape
    out = torch.empty_like(x)
    BLOCK_B = triton.next_power_of_2(B)
    BLOCK_N = triton.next_power_of_2(N)
    _argsort_sin_kernel[(1,)](x, out, B, N, BLOCK_B=BLOCK_B, BLOCK_N=BLOCK_N)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        return _launch(x)
