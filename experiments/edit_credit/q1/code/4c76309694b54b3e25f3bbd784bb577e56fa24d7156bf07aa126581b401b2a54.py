import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_isinf_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < M
    mask_n = offs_n < N

    ptr = X + (b * M + offs_m[:, None]) * N + offs_n[None, :]
    x = tl.load(ptr, mask=mask_m[:, None] & mask_n[None, :], other=0.0)

    posinf = tl.full((), float("inf"), dtype=x.dtype)
    neginf = tl.full((), float("-inf"), dtype=x.dtype)
    isinf = (x == posinf) | (x == neginf)
    keep = (offs_m[:, None] <= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
    result = isinf & keep

    out_ptr = Out + (b * M + offs_m[:, None]) * N + offs_n[None, :]
    tl.store(out_ptr, result, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, M, N = x.shape
        out = torch.empty((B, M, N), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE), B)
        _triu_isinf_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
