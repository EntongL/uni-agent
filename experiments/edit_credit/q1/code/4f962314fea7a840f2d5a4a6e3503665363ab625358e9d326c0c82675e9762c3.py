import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_leakyrelu_kernel(
    X, RM, RV, W, B, OUT,
    eps, alpha,
    C, HW,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    hw0 = tl.program_id(0) * BLOCK_HW
    n = tl.program_id(1)

    c = tl.arange(0, BLOCK_C)
    hw = tl.arange(0, BLOCK_HW)
    cmask = c < C

    rm = tl.load(RM + c, mask=cmask, other=0.0)
    rv = tl.load(RV + c, mask=cmask, other=0.0)
    w = tl.load(W + c, mask=cmask, other=0.0)
    b = tl.load(B + c, mask=cmask, other=0.0)
    inv_std = tl.rsqrt(rv + eps)

    base = n * C * HW + hw0
    # hw[hw, None] + (c[None, :] * HW)  -> offsets for [n, c, hw]
    off = base + (c[None, :] * HW) + hw[:, None]
    x = tl.load(X + off, mask=cmask[None, :], other=0.0)

    y = w[None, :] * (x - rm[None, :]) * inv_std[None, :] + b[None, :]
    y = tl.maximum(y, 0.0) + alpha * tl.minimum(y, 0.0)

    tl.store(OUT + off, y, mask=cmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)
        self.alpha = alpha

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        out = torch.empty_like(x)

        rm = self.batchnorm.running_mean
        rv = self.batchnorm.running_var
        wt = self.batchnorm.weight
        bs = self.batchnorm.bias
        eps = self.batchnorm.eps

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = 32
        grid = (HW // BLOCK_HW, N)
        _bn2d_leakyrelu_kernel[grid](
            x, rm, rv, wt, bs, out,
            eps, self.alpha,
            C, HW,
            BLOCK_C=BLOCK_C,
            BLOCK_HW=BLOCK_HW,
        )
        return out
