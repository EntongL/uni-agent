import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum(X, Y, OUT, B, M, N, K,
             BI: tl.constexpr, BJ: tl.constexpr, BK: tl.constexpr):
    # X: (B, M, K) fp32 ; Y: (B, K, N) fp32
    # OUT: (B * M * N) fp32 ; sum(OUT) == sum(bmm(X, Y)) == reference scalar.
    # pid0 -> b, pid1 -> M(i) tile, pid2 -> N(j) tile
    b = tl.program_id(0)
    i0 = tl.program_id(1) * BI
    j0 = tl.program_id(2) * BJ

    i = i0 + tl.arange(0, BI)
    j = j0 + tl.arange(0, BJ)
    k = tl.arange(0, BK)
    i_ok = i < M
    j_ok = j < N
    i2 = i[:, None]
    j2 = j[None, :]

    xb = X + b * (M * K)
    yb = Y + b * (K * N)

    acc = tl.zeros((BI, BJ), dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        ka = k0 + k
        a = tl.load(xb + i2 * K + ka[None, :], mask=i_ok[:, None], other=0.0)   # (BI, BK)
        c = tl.load(yb + ka[:, None] * N + j2, mask=j_ok[None, :], other=0.0)   # (BK, BJ)
        prod = a[:, :, None] * c[None, :, :]                                    # (BI, BK, BJ)
        acc += tl.sum(prod, axis=1)                                             # (BI, BJ)
    op = OUT + b * (M * N) + i2 * N + j2
    tl.store(op, acc, mask=i_ok & j_ok)


def _grid(B, M, N, BI, BJ):
    return (B, triton.cdiv(M, BI), triton.cdiv(N, BJ))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        N = y.shape[2]
        BI, BJ, BK = 16, 16, 8
        out = torch.empty(B * M * N, device=x.device, dtype=torch.float32)
        _bmm_sum[_grid(B, M, N, BI, BJ)](
            x, y, out, B, M, N, K, BI=BI, BJ=BJ, BK=BK)
        return out.sum()
