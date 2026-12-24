import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W, Y, N, HW, C, BLOCK_SIZE: tl.constexpr):
    """Per-channel PReLU over a 4D tensor (N, C, H, W).

    y[n, c, hw] = max(x, 0) + w[c] * min(x, 0)
    X/Y are contiguous 4D tensors; W is a 1D tensor of shape (C,).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * HW
    mask = offs < total

    # Decompose row-major flat offset: offs = ((n * C) + c) * HW + hw
    hw = offs % HW
    nc = offs // HW
    c = nc % C
    n = nc // C

    x = tl.load(X + offs, mask=mask, other=0.0)
    w = tl.load(W + c, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0) + w * tl.minimum(x, 0.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        total = N * C * HW
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        out1 = torch.empty_like(x)
        _prelu_kernel[grid](x, self.prelu1.weight, out1, N, HW, C, BLOCK_SIZE=BLOCK_SIZE)

        out2 = torch.empty_like(out1)
        _prelu_kernel[grid](out1, self.prelu2.weight, out2, N, HW, C, BLOCK_SIZE=BLOCK_SIZE)
        return out2
