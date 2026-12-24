import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, Out,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Grid: (batch, tile_m, tile_n)
    b = tl.program_id(0)
    tm = tl.program_id(1)
    tn = tl.program_id(2)

    rm = tm * BM + tl.arange(0, BM)
    rn = tn * BN + tl.arange(0, BN)

    mmask = rm < M
    nmask = rn < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        kmask = rk < K
        # X[b, m, k]
        xp = X + b * M * K + rm[:, None] * K + rk[None, :]
        x = tl.load(xp, mask=mmask[:, None] & kmask[None, :], other=0.0)
        # Y[b, k, n]
        yp = Y + b * K * N + rk[:, None] * N + rn[None, :]
        y = tl.load(yp, mask=kmask[:, None] & nmask[None, :], other=0.0)
        acc += tl.sum(tl.reshape(x[:, :, None], (BM, BK, 1)) *
                      tl.reshape(y[:, None, :], (BK, 1, BN)), axis=1)

    # Store the per-tile partial sum of the batch-b matrix into Out[b, tm, tn]
    TP = tl.num_programs(1) * tl.num_programs(2)
    outp = Out + b * TP + tm * tl.num_programs(2) + tn
    tl.store(outp, tl.sum(acc, axis=0))


@triton.jit
def _reduce_kernel(Out, Final, P,
                   BLOCK: tl.constexpr):
    # Single program sums all P partial values into Final[0]
    offs = tl.arange(0, BLOCK)
    total = tl.zeros((), dtype=tl.float32)
    for i in range(0, P, BLOCK):
        idx = i + offs
        vals = tl.load(Out + idx, mask=idx < P, other=0.0)
        total += tl.sum(vals, axis=0)
    tl.store(Final, total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        # Elementwise accumulation works for any size; keep tiles small.
        BM = 8
        BN = 8
        BK = 8

        tile_m = triton.cdiv(M, BM)
        tile_n = triton.cdiv(N, BN)
        P = B * tile_m * tile_n

        dev = x.device
        Out = torch.empty((P,), device=dev, dtype=torch.float32)
        Final = torch.empty((1,), device=dev, dtype=torch.float32)

        _bmm_sum_kernel[(B, tile_m, tile_n)](
            x, y, Out, M, N, K, BM=BM, BN=BN, BK=BK
        )

        BLOCK = min(triton.next_power_of_2(max(P, 1)), 1024)
        _reduce_kernel[(1,)](Out, Final, P, BLOCK=BLOCK)

        return Final


def get_inputs():
    batch_size = 2
    seq_len = 3
    feature_len = 4
    x = torch.randn(batch_size, seq_len, feature_len)
    y = torch.randn(batch_size, feature_len, seq_len)
    return [x, y]


def get_init_inputs():
    return []
