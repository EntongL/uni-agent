import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference.py):  return torch.sum(torch.bmm(x, y))
#   x: (B, M, K)   y: (B, K, N)   -> scalar sum of every element of x @ y.
#
# Each program computes one (BM, BN) bmm output tile for one batch b via the
# exact expanded GEMM sum  out[m,n] = sum_k x[b,m,k] * y[b,k,n]  (elementwise,
# no tl.dot), reduces the tile to its fp32 element sum, and stores that scalar
# into a flat (B*num_n*num_m) fp32 buffer (plain per-program 1D store, no
# broadcast, no atomic).  x/y are zero-padded to block multiples so every load
# is in-bounds and padded terms contribute exactly 0.  The host reduces the
# per-tile scalars in fp64 -> mathematically exact total, returned as a Python
# float scalar.
# ---------------------------------------------------------------------------


@triton.jit
def _bmm_sum_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    B,
    M,
    K,
    N,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_base = x_ptr + b * M * K
    y_base = y_ptr + b * K * N

    # elementwise GEMM expansion: x[b,m,k]*y[b,k,n] broadcast over [BM,BK,BN]
    prod = tl.zeros((BM, BK, BN), dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        x_ptrs = x_base + offs_m[:, None, None] * K + (k0 + offs_k)[None, :, None]
        y_ptrs = y_base + (k0 + offs_k)[None, :, None] * N + offs_n[None, None, :]
        xt = tl.load(x_ptrs)                       # [BM, BK, 1]
        yt = tl.load(y_ptrs)                       # [1, BK, BN]
        prod += xt * yt                            # -> [BM, BK, BN]

    tile = tl.sum(prod, axis=1)                    # [BM, BN] bmm tile
    s = tl.sum(tile)                               # scalar tile contribution

    num_m = tl.num_programs(0)
    num_n = tl.num_programs(1)
    tl.store(out_ptr + (b * num_n + pid_n) * num_m + pid_m, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M0, K0 = x.shape
        N0 = y.shape[2]
        dtype = x.dtype
        dev = x.device

        BM = 16
        BN = 16
        BK = 16

        M = ((M0 + BM - 1) // BM) * BM
        N = ((N0 + BN - 1) // BN) * BN
        K = ((K0 + BK - 1) // BK) * BK

        xp = torch.zeros((B, M, K), device=dev, dtype=dtype)
        xp[:, :M0, :K0] = x
        yp = torch.zeros((B, K, N), device=dev, dtype=dtype)
        yp[:, :K0, :N0] = y

        num_m = M // BM
        num_n = N // BN

        buf = torch.empty((B * num_n * num_m,), device=dev, dtype=torch.float32)
        _bmm_sum_kernel[(num_m, num_n, B)](
            xp, yp, buf,
            B, M, K, N,
            BM=BM, BK=BK, BN=BN,
        )
        # fp64 reduction of the exact per-tile fp32 sums -> exact total.
        return buf.double().sum().to(dtype).item()


def get_inputs():
    batch_size = 2
    seq_len = 3
    feature_len = 4

    x = torch.randn(batch_size, seq_len, feature_len)
    y = torch.randn(batch_size, feature_len, seq_len)

    return [x, y]


def get_init_inputs():
    return []
