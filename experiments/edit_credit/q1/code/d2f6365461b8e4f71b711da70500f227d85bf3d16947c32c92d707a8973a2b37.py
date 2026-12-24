import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_nan2num_kernel(
    X, Y, Out,
    B, M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    POS_INF: tl.constexpr, NEG_INF: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    # per-batch pointers
    x_base = X + pid_b.to(tl.int64) * M * K
    y_base = Y + pid_b.to(tl.int64) * K * N

    x_ptrs = x_base + rm[:, None].to(tl.int64) * K + rk[None, :]
    y_ptrs = y_base + rk[:, None].to(tl.int64) * N + rn[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        y_ptrs += BK * N

    # nan_to_num: NaN->0, +Inf->POS_INF, -Inf->NEG_INF
    is_nan = tl.isnan(acc)
    acc = tl.where(is_nan, 0.0, acc)
    is_posinf = tl.isinf(acc) & (acc > 0)
    acc = tl.where(is_posinf, POS_INF, acc)
    is_neginf = tl.isinf(acc) & (acc < 0)
    acc = tl.where(is_neginf, NEG_INF, acc)

    out_base = Out + pid_b.to(tl.int64) * M * N
    out_ptrs = out_base + rm[:, None].to(tl.int64) * N + rn[None, :]
    tl.store(out_ptrs, acc)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        # float32 max finite approx for nan_to_num posinf/neginf defaults
        if x.dtype == torch.float32:
            finf = 3.4028234663852886e+38
        elif x.dtype == torch.float16:
            finf = 65504.0
        elif x.dtype == torch.bfloat16:
            finf = 3.3895313892515355e+38
        else:
            finf = float(torch.finfo(x.dtype).max)

        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_nan2num_kernel[grid](
            x, y, out,
            B, M, K, N,
            BM=BM, BN=BN, BK=BK,
            POS_INF=finf, NEG_INF=-finf,
        )
        return out
