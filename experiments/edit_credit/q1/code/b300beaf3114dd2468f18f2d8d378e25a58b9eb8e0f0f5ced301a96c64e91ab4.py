import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_gemm_kernel(
    X, Y, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    xb = X + b * M * K
    yb = Y + b * K * N
    cb = C + b * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(xb + rm[:, None] * K + rk[None, :],
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        c = tl.load(yb + rk[:, None] * N + rn[None, :],
                    mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, c)

    cmask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(cb + rm[:, None] * N + rn[None, :], acc, mask=cmask)


@triton.jit
def _reduce_sum_kernel(C, OUT, total, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    vals = tl.load(C + offs, mask=offs < total, other=0.0)
    s = tl.sum(vals)
    tl.atomic_add(OUT, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        c = torch.empty((B, M, N), device=x.device, dtype=torch.float32)
        out = torch.zeros((), device=x.device, dtype=torch.float32)

        BM = 16
        BN = 16
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_gemm_kernel[grid](x, y, c, M, N, K, BM=BM, BN=BN, BK=BK)

        total = B * M * N
        RBLOCK = 1024
        rgrid = (triton.cdiv(total, RBLOCK),)
        _reduce_sum_kernel[rgrid](c, out, total, BLOCK=RBLOCK)

        return out


def get_inputs():
    batch_size = 2
    seq_len = 3
    feature_len = 4
    x = torch.randn(batch_size, seq_len, feature_len)
    y = torch.randn(batch_size, feature_len, seq_len)
    return [x, y]


def get_init_inputs():
    return []
