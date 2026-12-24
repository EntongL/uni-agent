import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(X, W, Y,
                       HW, C_HW,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.program_id(1)

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    x = tl.load(X + c * C_HW + offs, mask=mask)
    xt = tl.math.tanh(x)
    w = tl.load(W + c)
    pos = tl.maximum(xt, 0.0)
    neg = tl.minimum(xt, 0.0)
    y = pos + (1.0 - w) * neg
    tl.store(Y + c * C_HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.p = nn.Parameter(torch.full((num_parameters,), 0.25, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        C_HW = HW
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(HW, BLOCK_SIZE), C)
        _tanh_prelu_kernel[grid](x, self.p, out, HW, C_HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
