import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_leakyrelu_kernel(
    X, RM, RV, W, B, OUT,
    eps, alpha,
    C, H, W_, HW,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)  # spatial location index in [0, HW)
    n = tl.program_id(1)    # batch index in [0, N)

    c = tl.arange(0, BLOCK_C)
    mask = c < C

    x = tl.load(X + ((n * C) + c)[None, :] * HW + pid[:, None],
                mask=mask[None, :], other=0.0)
    rm = tl.load(RM + c, mask=mask, other=0.0)
    rv = tl.load(RV + c, mask=mask, other=0.0)
    w = tl.load(W + c, mask=mask, other=0.0)
    b = tl.load(B + c, mask=mask, other=0.0)

    var = rv + eps
    inv_std = tl.rsqrt(var)

    # out[n,c,hw] = w[c]*(x - rm[c])*inv_std[c] + b[c]
    y = w * (x - rm) * inv_std + b

    # LeakyReLU: max(y,0) + alpha*min(y,0)
    y = tl.maximum(y, 0.0) + alpha * tl.minimum(y, 0.0)

    tl.store(OUT + ((n * C) + c)[None, :] * HW + pid[:, None], y,
             mask=mask[None, :])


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
        # grid: (HW, N)
        _bn2d_leakyrelu_kernel[(HW, N)](
            x, rm, rv, wt, bs, out,
            eps, self.alpha,
            C, H, W, HW,
            BLOCK_C=BLOCK_C,
        )
        return out
