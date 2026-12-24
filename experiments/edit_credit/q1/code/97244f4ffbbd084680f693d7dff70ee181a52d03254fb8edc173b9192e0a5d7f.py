import torch
import triton
import triton.language as tl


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
    """One program computes one (BM, BN) output tile of bmm(x, y) for one batch
    index b and atomically adds that tile's fp32 element sum to a shared
    fp64 accumulator.  x and y are zero-padded to (B, M, K) / (B, K, N) with
    M, K, N multiples of the block sizes, so every pointer load is in-bounds.
    The fp32 tile values equal the unpadded bmm values exactly (padding is 0),
    so the reduced total equals torch.sum(torch.bmm(x, y)).
    """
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

    tl.atomic_add(out_ptr, tl.sum(acc))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M0, K0 = x.shape
        N0 = y.shape[2]
        dtype = x.dtype

        BM = 16
        BN = 16
        BK = 16

        M = ((M0 + BM - 1) // BM) * BM
        N = ((N0 + BN - 1) // BN) * BN
        K = ((K0 + BK - 1) // BK) * BK

        # Zero-pad to block multiples; in-bounds loads, exact bmm values.
        xp = torch.zeros((B, M, K), device=x.device, dtype=dtype)
        yp = torch.zeros((B, K, N), device=x.device, dtype=dtype)
        xp[:, :M0, :K0] = x
        yp[:, :K0, :N0] = y

        num_m = M // BM
        num_n = N // BN

        out = torch.zeros((), device=x.device, dtype=torch.float64)
        _bmm_sum_kernel[(num_m, num_n, B)](
            xp, yp, out,
            B, M, K, N,
            BM=BM, BK=BK, BN=BN,
        )
        return out.item()


def get_inputs():
    batch_size = 2
    seq_len = 3
    feature_len = 4

    x = torch.randn(batch_size, seq_len, feature_len)
    y = torch.randn(batch_size, feature_len, seq_len)

    return [x, y]


def get_init_inputs():
    return []
