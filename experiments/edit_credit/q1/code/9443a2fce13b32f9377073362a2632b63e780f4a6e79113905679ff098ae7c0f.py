import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, Y, B, HW, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    src_b = B - 1 - pid_b
    offs = tl.arange(0, BLOCK_SIZE)
    col = pid_t * BLOCK_SIZE + offs
    mask = col < HW
    src = (src_b * HW + col).to(tl.int64)
    dst = (pid_b * HW + col).to(tl.int64)
    x = tl.load(X + src, mask=mask)
    y = 1.0 / (1.0 + tl.exp(-x))
    tl.store(Y + dst, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        B = shape[0]
        HW = x.numel() // B
        x2 = x.view(B, HW)
        y = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        num_tiles = triton.cdiv(HW, BLOCK_SIZE)
        grid = (B, num_tiles)
        _flip_sigmoid_kernel[grid](x2, y, B, HW, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(shape)
