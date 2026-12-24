import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _double_prelu_kernel(X, W1, W2, Y, N, HW, C, BLOCK_SIZE: tl.constexpr):
    """Fused double per-channel PReLU over a 4D tensor (N, C, H, W).

    t = max(x, 0) + w1[c] * min(x, 0)
    y = max(t, 0) + w2[c] * min(t, 0)
    X/Y are contiguous 4D tensors; W1/W2 are 1D tensors of shape (C,).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * HW
    mask = offs < total

    # Decompose row-major flat offset: offs = ((n * C) + c) * HW + hw
    hw = offs % HW
    nc = offs // HW
    c = nc % C

    x = tl.load(X + offs, mask=mask, other=0.0)
    w1 = tl.load(W1 + c, mask=mask, other=0.0)
    w2 = tl.load(W2 + c, mask=mask, other=0.0)

    t = tl.maximum(x, 0.0) + w1 * tl.minimum(x, 0.0)
    y = tl.maximum(t, 0.0) + w2 * tl.minimum(t, 0.0)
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

        out = torch.empty_like(x)
        _double_prelu_kernel[grid](
            x, self.prelu1.weight, self.prelu2.weight, out, N, HW, C,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
