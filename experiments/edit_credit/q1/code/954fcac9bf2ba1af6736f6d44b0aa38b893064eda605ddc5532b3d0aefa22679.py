import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(X, W, B, Y, eps, C, HW, N, BLOCK_HW: tl.constexpr):
    # one program per (batch, channel) row
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    xbase = X + (n * C + c) * HW
    ybase = Y + (n * C + c) * HW

    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    x = tl.load(xbase + offs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + c).to(tl.float32)
    b = tl.load(B + c).to(tl.float32)

    y = (xc * rstd * w + b).to(x.dtype)
    tl.store(ybase + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, Wd = x.shape
        HW = H * Wd
        y = torch.empty_like(x)

        BLOCK_HW = triton.next_power_of_2(HW)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x
            b = x
        grid = (N * C,)
        _groupnorm_kernel[grid](
            x, w, b, y, self.eps, C, HW, N, BLOCK_HW=BLOCK_HW,
        )
        return y
