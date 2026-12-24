import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_tan_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs_m = row * BLOCK + tl.arange(0, BLOCK)
    offs_n = col * BLOCK + tl.arange(0, BLOCK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    # keep only upper triangle (row <= col)
    triu_mask = offs_m[:, None] <= offs_n[None, :]
    tan_x = tl.sin(x) / tl.cos(x)
    result = tl.where(triu_mask, tan_x, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = 16
        grid = (triton.cdiv(M, BLOCK), triton.cdiv(N, BLOCK))
        _triu_tan_kernel[grid](x, out, M, N, BLOCK=BLOCK)
        return out
