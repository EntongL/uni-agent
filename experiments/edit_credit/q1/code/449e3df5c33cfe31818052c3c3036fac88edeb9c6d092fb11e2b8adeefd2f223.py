import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr,
                        M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=float('-inf')).to(tl.float64)

    row_max = tl.max(x, axis=1)
    shifted = tl.exp(x - row_max[:, None])
    row_sum = tl.sum(shifted, axis=1)
    sm = shifted / row_sum[:, None]

    out = tl.cos(sm)
    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        M = B * H
        N = W

        out = torch.empty(x.shape, dtype=torch.float64, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _softmax_cos_kernel[grid](x, out, M, N,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out.to(x.dtype)
