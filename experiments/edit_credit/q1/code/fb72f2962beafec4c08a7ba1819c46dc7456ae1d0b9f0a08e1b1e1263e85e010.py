import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, out,
                    M, K, N,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = X + b * (M * K)
    y_base = Y + b * (K * N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in tl.range(0, K, BK):
        x_ptrs = x_base + offs_m[:, None] * K + offs_k[None, :]
        y_ptrs = y_base + offs_k[:, None] * N + offs_n[None, :]
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        y = tl.load(y_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(x, y)

    acc = acc.to(tl.float32)
    tile_sum = tl.sum(acc)
    tl.atomic_add(out, tile_sum)


def _next_pow2(x):
    return max(16, triton.next_power_of_2(x))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        dtype = x.dtype

        out = torch.zeros((), device=x.device, dtype=torch.float32)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_sum_kernel[grid](x, y, out, M, K, N, BM=BM, BN=BN, BK=BK)

        return out.to(dtype)


def get_inputs():
    batch_size = 2
    seq_len = 3
    feature_len = 4
    x = torch.randn(batch_size, seq_len, feature_len)
    y = torch.randn(batch_size, feature_len, seq_len)
    return [x, y]


def get_init_inputs():
    return []
