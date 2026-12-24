import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_interleave_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # source index for row 2*i is i
    src_i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M) // 2
    in_ptrs = x_ptr + src_i[:, None] * N + offs_n[None, :]
    val = tl.load(in_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    val = tl.maximum(val, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, val, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M * 2, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 32
        grid = (triton.cdiv(M * 2, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _relu_interleave_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
