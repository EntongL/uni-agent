import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_fused_kernel(
    X, Y, OUT,
    B, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Single program computes sum over all b,m,n of (x[b] @ y[b])[m, n].
    # result[m, n] = sum_k x[b, m, k] * y[b, k, n]
    total = tl.zeros((BM, BN), dtype=tl.float32)

    for b in range(B):
        xb = X + b * M * K
        yb = Y + b * K * N
        for m0 in range(0, M, BM):
            for n0 in range(0, N, BN):
                rm = m0 + tl.arange(0, BM)
                rn = n0 + tl.arange(0, BN)
                acc = tl.zeros((BM, BN), dtype=tl.float32)
                for k0 in range(0, K, BK):
                    rk = k0 + tl.arange(0, BK)
                    a = tl.load(xb + rm[:, None] * K + rk[None, :],
                                mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
                    c = tl.load(yb + rk[:, None] * N + rn[None, :],
                                mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
                    acc += tl.sum(a[:, :, None] * c[None, :, :], axis=1)
                total += acc

    s = tl.sum(total)
    tl.store(OUT, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        out = torch.empty((), device=x.device, dtype=torch.float32)

        BM = 16
        BN = 16
        BK = 16

        _bmm_sum_fused_kernel[(1,)](x, y, out, B, M, N, K,
                                    BM=BM, BN=BN, BK=BK)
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
