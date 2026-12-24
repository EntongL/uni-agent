import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    X_ptr, Y_ptr, Out_ptr,
    M, K, N,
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

    a_ptrs = x_base + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = y_base + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        km = offs_k < K
        a = tl.load(a_ptrs, mask=mask_m[:, None] & km[None, :], other=0.0)
        bt = tl.load(b_ptrs, mask=km[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, bt, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    acc = acc * acc

    c_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](x, y, out, M, K, N,
                                 BM=BM, BN=BN, BK=BK)
        return out
