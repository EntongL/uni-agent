import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_normalize_kernel(X, Out, M, H, W, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X is the squeezed tensor of shape (M, H, W). Normalize along dim=0 (size M).
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < (H * W)
    idx = offs_m[:, None] * (H * W) + offs_n[None, :]
    x = tl.load(X + idx, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    y = x / norm
    tl.store(Out + idx, y, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.squeeze(x)
        out = torch.empty_like(x)
        m, h, w = x.shape
        BLOCK_M = triton.next_power_of_2(m)
        BLOCK_N = 64
        grid = (triton.cdiv(h * w, BLOCK_N),)
        _squeeze_normalize_kernel[grid](x, out, m, h, w,
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
