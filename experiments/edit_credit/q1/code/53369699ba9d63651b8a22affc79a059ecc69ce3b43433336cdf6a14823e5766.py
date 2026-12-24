import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_dot(X, Y, OUT, B, M, N, K,
                 BMM: tl.constexpr, BMN: tl.constexpr, BK: tl.constexpr):
    # X: (B, M, K) fp32 ; Y: (B, K, N) fp32
    # OUT: (B * M * N) ; total = sum(OUT) == sum(bmm(X, Y))
    # pid0 -> b, pid1 -> M-tile, pid2 -> N-tile
    b = tl.program_id(0)
    m0 = tl.program_id(1) * BMM
    n0 = tl.program_id(2) * BMN

    m = m0 + tl.arange(0, BMM)
    n = n0 + tl.arange(0, BMN)
    k = tl.arange(0, BK)
    m_ok = m < M
    n_ok = n < N

    acc = tl.zeros((BMM, BMN), dtype=tl.float32)
    xb = X + b * (M * K)
    yb = Y + b * (K * N)
    for k0 in tl.range(0, K, BK):
        k_abs = k0 + k
        k_ok = k_abs < K
        a = tl.load(xb + m[:, None] * K + k_abs[None, :], mask=(m_ok & k_ok)[None, :], other=0.0)
        bb = tl.load(yb + k_abs[:, None] * N + n[None, :], mask=(k_ok & n_ok)[:, None], other=0.0)
        acc += tl.dot(a, bb)
    op = OUT + b * (M * N) + m[:, None] * N + n[None, :]
    tl.store(op, acc, mask=(m_ok & n_ok)[None, :])


def _grid(B, M, N, BMM, BMN):
    return (B, triton.cdiv(M, BMM), triton.cdiv(N, BMN))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        N = y.shape[2]
        BMM, BMN, BK = 8, 8, 8
        out = torch.empty(B * M * N, device=x.device, dtype=torch.float32)
        _bmm_sum_dot[_grid(B, M, N, BMM, BMN)](
            x, y, out, B, M, N, K, BMM=BMM, BMN=BMN, BK=BK)
        return out.sum()
