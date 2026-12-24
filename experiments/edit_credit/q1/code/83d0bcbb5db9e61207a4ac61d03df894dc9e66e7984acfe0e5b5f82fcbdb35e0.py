import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    M,
    K,
    N,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    """One program computes one (BM, BN) output tile for one batch index b,
    dot-products over the full K, and stores the whole-tile contribution
    (a scalar) into out_ptr[b * num_n * num_m + n * num_m + m]. The host
    then reduces these per-tile scalars in fp64 to obtain the grand sum."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_base = x_ptr + b * M * K
    y_base = y_ptr + b * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        x_ptrs = x_base + offs_m[:, None] * K + (k0 + offs_k)[None, :]
        y_ptrs = y_base + (k0 + offs_k)[:, None] * N + offs_n[None, :]
        x_tile = tl.load(x_ptrs)
        y_tile = tl.load(y_ptrs)
        acc = tl.dot(x_tile, y_tile, acc)

    part = tl.sum(acc)
    num_m = tl.num_programs(0)
    num_n = tl.num_programs(1)
    tl.store(out_ptr + (b * num_n + pid_n) * num_m + pid_m, part)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        batch_size, seq_len, feature_len = x.shape
        dtype = x.dtype
        M, K, N = seq_len, feature_len, seq_len

        # Pick block sizes that divide padded dims; use powers of two for tl.dot.
        BM = 16
        BN = 16
        BK = 16

        padded_m = ((M + BM - 1) // BM) * BM
        padded_n = ((N + BN - 1) // BN) * BN
        padded_k = ((K + BK - 1) // BK) * BK

        num_m = padded_m // BM
        num_n = padded_n // BN

        # Zero-pad to block multiples so every tile element maps in-bounds;
        # out-of-bounds rows/cols contribute 0 to the sum.
        xp = torch.zeros((batch_size, padded_m, padded_k), device=x.device, dtype=dtype)
        yp = torch.zeros((batch_size, padded_k, padded_n), device=x.device, dtype=dtype)
        xp[:, :M, :K] = x
        yp[:, :K, :N] = y

        out = torch.empty((batch_size, num_n, num_m), device=x.device, dtype=torch.float32)
        _bmm_sum_kernel[(num_m, num_n, batch_size)](
            xp, yp, out,
            M, K, N,
            BM=BM, BK=BK, BN=BN,
        )
        total = out.to(torch.float64).sum()
        return total.to(dtype)


def get_inputs():
    batch_size = 2
    seq_len = 3
    feature_len = 4

    x = torch.randn(batch_size, seq_len, feature_len)
    y = torch.randn(batch_size, feature_len, seq_len)

    return [x, y]


def get_init_inputs():
    return []
