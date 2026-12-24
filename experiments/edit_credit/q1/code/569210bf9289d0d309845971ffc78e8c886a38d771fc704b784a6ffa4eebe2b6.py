import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    X_ptr, Y_ptr, Out_ptr,
    B, M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    x_base = X_ptr + b * (M * K)
    y_base = Y_ptr + b * (K * N)
    out_base = Out_ptr + b * (M * N)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        koff = k * BK + offs_k
        km = koff < K
        a = tl.load(x_base + offs_m[:, None] * K + koff[None, :],
                    mask=mask_m[:, None] & km[None, :], other=0.0)
        bt = tl.load(y_base + koff[:, None] * N + offs_n[None, :],
                     mask=km[:, None] & mask_n[None, :], other=0.0)
        prod = a[:, :, None] * bt[None, :, :]
        acc += tl.sum(prod, 1)

    acc = acc * acc

    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_base + offs_m[:, None] * N + offs_n[None, :], acc, mask=out_mask)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = max(1, _next_pow2(M))
        BN = max(1, _next_pow2(N))
        BK = max(1, _next_pow2(K))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](x, y, out, B, M, K, N, BM=BM, BN=BN, BK=BK)
        return out
