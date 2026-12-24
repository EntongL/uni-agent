import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(x_ptr, y_ptr, out_ptr,
                        B, M, K, N,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    x_base = x_ptr + b * M * K
    y_base = y_ptr + b * K * N
    out_base = out_ptr + b * M * N

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K):
        xk = tl.load(x_base + offs_m * K + k, mask=mask_m, other=0.0)
        yk = tl.load(y_base + k * N + offs_n, mask=mask_n, other=0.0)
        acc += xk[:, None] * yk[None, :]

    acc = acc * acc

    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = min(_next_pow2(M), 64)
        BN = min(_next_pow2(N), 64)
        if BM < 1:
            BM = 1
        if BN < 1:
            BN = 1

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](x, y, out, B, M, K, N, BM=BM, BN=BN)
        return out
