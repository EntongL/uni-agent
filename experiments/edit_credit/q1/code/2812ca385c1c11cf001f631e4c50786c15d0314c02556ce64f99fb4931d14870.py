import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(
    X, W, B, Y,
    HW, eps,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_hw = tl.arange(0, BLOCK_HW)
    mask = offs_hw < HW
    x_ptrs = X + pid * HW + offs_hw
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    mean = tl.sum(x, 0) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + pid)
    b = tl.load(B + pid)

    y = xc * rstd * w + b
    y_ptrs = Y + pid * HW + offs_hw
    tl.store(y_ptrs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)
        C_ = C
        HW_ = HW
        eps = self.eps
        BLOCK_HW = triton.next_power_of_2(HW)
        _gn_fwd_kernel[(C_,)](
            x, self.weight, self.bias, y,
            HW_, eps,
            BLOCK_HW=BLOCK_HW,
        )
        return y
