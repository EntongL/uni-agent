import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, Y, B, HW, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    src_b = B - 1 - pid_b
    blk = pid_t * BLOCK_SIZE
    offs = blk + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    src = (src_b * HW + offs).to(tl.int64)
    dst = (pid_b * HW + offs).to(tl.int64)
    x = tl.load(X + src, mask=mask)
    y = 1.0 / (1.0 + tl.exp(-x))
    tl.store(Y + dst, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 1:
            B = shape[0]
            HW = 1
            x2 = x.view(B, 1)
        else:
            B = shape[0]
            HW = x.numel() // B
            x2 = x.view(B, HW)
        y = torch.empty_like(x2)
        BLOCK_SIZE = min(triton.next_power_of_2(HW), 1024)
        num_tiles = triton.cdiv(HW, BLOCK_SIZE)
        grid = (B, num_tiles)
        _flip_sigmoid_kernel[grid](x2, y, B, HW, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(shape)
