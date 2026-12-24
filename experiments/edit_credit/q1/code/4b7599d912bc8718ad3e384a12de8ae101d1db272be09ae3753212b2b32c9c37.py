import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, Y, N, HW, B, BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    off_m = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_m = off_m < HW
    src_n = N - 1 - pid_n
    x = tl.load(X + src_n * HW + off_m, mask=mask_m)
    y = tl.sigmoid(x)
    tl.store(Y + pid_n * HW + off_m, y, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        HW = x.numel() // N
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        x2 = x.view(N, HW)
        o2 = out.view(N, HW)
        B = 128
        grid = (N, triton.cdiv(HW, B))
        _flip_sigmoid_kernel[grid](x2, o2, N, HW, B, BLOCK_SIZE=B)
        return out
