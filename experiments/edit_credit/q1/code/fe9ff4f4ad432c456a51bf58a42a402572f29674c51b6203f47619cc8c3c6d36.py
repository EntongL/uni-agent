import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(x_ptr, out_ptr, height, width,
                            BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    batch = tl.program_id(0)
    h = tl.arange(0, BLOCK_H)
    w = tl.arange(0, BLOCK_W)
    offs = (h[:, None] * width) + w[None, :]
    x = tl.load(x_ptr + batch * height * width + offs)
    s = tl.sum(x)
    result = tl.where(s > 0, s, s * 0.01)
    out = tl.full((BLOCK_H, BLOCK_W), result, dtype=x.dtype)
    tl.store(out_ptr + batch * height * width + offs, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch, 1, height, width), device=x.device, dtype=x.dtype)
        BLOCK_H = triton.next_power_of_2(height)
        BLOCK_W = triton.next_power_of_2(width)
        _sum_leaky_relu_kernel[(batch,)](
            x, out, height, width,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
