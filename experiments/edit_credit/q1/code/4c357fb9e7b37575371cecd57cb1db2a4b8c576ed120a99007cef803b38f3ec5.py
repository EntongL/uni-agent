import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_broadcast(X, Y, OUT, B, M, N, K,
                       BI: tl.constexpr, BJ: tl.constexpr, BK: tl.constexpr):
    # X: (B, M, K) float32 ; Y: (B, K, N) float32
    # OUT: (B * M * N) partial sums ; total = sum(OUT) == sum(bmm(X, Y))
    # pid0 -> batch b, pid1 -> i-tile (row of M), pid2 -> j-tile (col of N)
    b = tl.program_id(0)
    i0 = tl.program_id(1) * BI
    j0 = tl.program_id(2) * BJ

    i_off = i0 + tl.arange(0, BI)
    j_off = j0 + tl.arange(0, BJ)
    k_off = tl.arange(0, BK)

    i_ok = i_off < M
    j_ok = j_off < N
    i2 = i_off[:, None]
    j2 = j_off[None, :]
    k2 = k_off[None, :]

    acc = tl.zeros((BI, BJ), dtype=tl.float32)
    xb_base = X + b * (M * K)
    yb_base = Y + b * (K * N)
    for k0 in tl.range(0, K, BK):
        k_abs = k0 + k_off
        k_ok = k_abs < K
        xm = tl.load(xb_base + i2 * K + k2, mask=i2 * 0 + k_ok & i_ok, other=0.0)
        # xm shape (BI, BK)
        ym = tl.load(yb_base + k2 * N + j2, mask=(k_ok & j_ok)[None, :], other=0.0)
        # ym shape (BK, BJ)
        # contrib[i, j] = sum_k xm[i, k] * ym[k, j]
        contrib = tl.sum(xm[:, :, None] * ym[None, :, :], axis=1)
        acc += contrib
    op = OUT + b * (M * N) + i2 * N + j2
    tl.store(op, acc, mask=(i_ok & j_ok)[:, None] & (i_ok & j_ok)[None, :])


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
        BI, BJ, BK = 16, 16, 16
        out = torch.empty(B * M * N, device=x.device, dtype=torch.float32)
        _bmm_sum_broadcast[_grid(B, M, N, BI, BJ)](
            x, y, out, B, M, N, K, BI=BI, BJ=BJ, BK=BK)
        return out.sum()
