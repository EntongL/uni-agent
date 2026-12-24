import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(
    X, Y, ACC,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    # x[b] : (M, K)
    # y[b] : (K, N)
    xb = X + b * M * K
    yb = Y + b * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(xb + rm[:, None] * K + rk[None, :],
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        c = tl.load(yb + rk[:, None] * N + rn[None, :],
                    mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, c)

    # add this tile's sum into the global accumulator (scalar at ACC[0])
    tile_sum = tl.sum(acc)
    tl.atomic_add(ACC, tile_sum)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        acc = torch.zeros((), device=x.device, dtype=torch.float32)

        BM = min(triton.next_power_of_2(M), 16)
        BN = min(triton.next_power_of_2(N), 16)
        BK = min(triton.next_power_of_2(K), 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_sum_kernel[grid](x, y, acc, M, N, K, BM=BM, BN=BN, BK=BK)

        return acc


def get_inputs():
    batch_size = 2
    seq_len = 3
    feature_len = 4
    x = torch.randn(batch_size, seq_len, feature_len)
    y = torch.randn(batch_size, feature_len, seq_len)
    return [x, y]


def get_init_inputs():
    return []
