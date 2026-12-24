import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, Y, N, HW, B, BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    off_m = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    src_n = N - 1 - pid_n
    base = src_n * HW + off_m
    x = tl.load(X + base)
    y = tl.sigmoid(x)
    tl.store(Y + pid_n * HW + off_m, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        HW = 1
        for s in shape[1:]:
            HW = HW * s
        x2 = x.reshape(N, HW)
        out = torch.empty_like(x2)
        B = 1024
        grid = (N, triton.cdiv(HW, B))
        _flip_sigmoid_kernel[grid](x2, out, N, HW, B, BLOCK_SIZE=B)
        return out.reshape(shape)
