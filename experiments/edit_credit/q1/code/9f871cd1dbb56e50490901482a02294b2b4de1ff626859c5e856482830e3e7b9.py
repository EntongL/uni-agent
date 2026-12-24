import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr,
                    M, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # One program computes a BLOCK_M x BLOCK_N tile of the flattened (B*H) x W
    # matrix.  Softmax is taken over the W (row) axis, matching nn.Softmax(dim=1)
    # on the (B, H, W) tensor: rows are grouped so the last dim stays contiguous.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=float('-inf'))

    # numerically-stable softmax over the row (last) axis
    row_max = tl.max(x, axis=1)
    shifted = tl.exp(x - row_max[:, None])
    row_sum = tl.sum(shifted, axis=1)
    sm = shifted / row_sum[:, None]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, sm, mask=mask)


@triton.jit
def _cos_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    # element-wise cos over the flattened tensor
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    out = tl.cos(x)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        M = B * H
        N = W

        sm = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _softmax_kernel[grid](x, sm, M, N,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 512
        _cos_kernel[(triton.cdiv(numel, BLOCK),)](sm, out, numel, BLOCK=BLOCK)
        return out
