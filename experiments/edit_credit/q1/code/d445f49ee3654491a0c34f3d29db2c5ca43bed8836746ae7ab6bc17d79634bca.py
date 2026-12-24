import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(X, Y, Zs, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    mn = tl.minimum(x, y)
    res = tl.log2(mn + Zs)
    tl.store(Out + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        out = torch.empty_like(x)
        x3 = x.reshape(-1)
        y3 = y.reshape(-1)
        out3 = out.reshape(-1)
        n_elements = x3.numel()
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_log2_kernel[grid](x3, y3, float(z), out3, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    batch_size = 128
    height, width = 64, 64
    x = torch.rand(batch_size, height, width) * 100
    y = torch.rand(batch_size, height, width) * 100
    z = 1e-5
    return [x, y, z]


def get_init_inputs():
    return []
