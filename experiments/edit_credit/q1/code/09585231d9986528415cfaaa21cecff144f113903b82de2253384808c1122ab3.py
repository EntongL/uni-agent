import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_transpose_kernel(x_ptr, y_ptr, M, N,
                            BM: tl.constexpr, BN: tl.constexpr):
    # x is (M, N) row-major. y is (N, M) row-major.
    # pid0 tiles over M (rows of x), pid1 tiles over N (cols of x).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # Load tile of x: shape (BM, BN)
    x_ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)

    # torch.round == round half to even. Implement via integer division by 2
    # (truncation toward zero of the nearest even integer).
    x_i = (x * 2.0).to(tl.int32)
    rounded = (x_i // 2) * 2
    x = (rounded // 2).to(x.dtype)

    # Transpose: y[offs_n, offs_m] = x[offs_m, offs_n]
    y_ptrs = y_ptr + offs_n[:, None] * M + offs_m[None, :]
    tl.store(y_ptrs, tl.trans(x), mask=mask_n[:, None] & mask_m[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty((N, M), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _round_transpose_kernel[grid](x, y, M, N, BM=BM, BN=BN)
        return y
