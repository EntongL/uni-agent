import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Y, H2, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_base = X + row * (2 * H2)
    y_base = Y + row * H2
    for start in tl.range(0, H2, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < H2
        a = tl.load(x_base + offs, mask=mask)
        b = tl.load(x_base + H2 + offs, mask=mask)
        a = tl.minimum(tl.maximum(a, 0.0), 6.0)
        b = tl.minimum(tl.maximum(b, 0.0), 6.0)
        y = a * b
        tl.store(y_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        H = x.shape[-1]
        H2 = H // 2
        shape = list(x.shape)
        shape[-1] = H2
        out = torch.empty(tuple(shape), device=x.device, dtype=x.dtype)
        total_rows = x.numel() // H
        _relu6_glu_kernel[(total_rows,)](x, out, H2, BLOCK_SIZE=128)
        return out
