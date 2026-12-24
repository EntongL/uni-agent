import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    row = pid_b * M + offs_m
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x_ptrs = X + row[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    keep = (offs_m[:, None] >= offs_n[None, :]) & mask
    sign = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    result = tl.where(keep, sign, 0.0)

    out_ptrs = Out + row[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        if x.dim() == 3:
            B, M, N = x.shape
        else:
            B, M, N = 1, x.shape[0], x.shape[1]

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _tril_sign_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
