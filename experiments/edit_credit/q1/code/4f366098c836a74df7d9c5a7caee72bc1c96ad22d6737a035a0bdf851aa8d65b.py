import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_train_hardtanh_kernel(X, Y,
                                weight, bias,
                                eps, alpha,
                                C, HW, N,
                                BLOCK_SIZE: tl.constexpr):
    # Single kernel.  One program per channel c.
    #
    # X is contiguous (N, C, H, W); element (n, c, hw) is at (n*C + c)*HW + hw.
    #
    # PyTorch BatchNorm2d in TRAIN mode normalizes each channel using the batch
    # statistics (mean/var over the N*H*W elements of that channel), then applies
    # affine weight/bias, then hardtanh clamps to [-alpha, alpha]:
    #   y = (x - mean_c) / sqrt(var_c + eps) * weight[c] + bias[c]
    # where var_c is the unbiased (N-1) denominator variance, matching torch.
    #
    # Pass 1 accumulates sum / sum-of-squares over the whole channel by walking
    # n in the outer loop and hw in contiguous BLOCK tiles (coalesced, no div/mod).
    # Pass 2 normalizes every (n, c) plane of this channel.
    c = tl.program_id(0)

    w = tl.load(weight + c)
    b = tl.load(bias + c)

    total = N * HW
    s = tl.zeros((), dtype=X.dtype.element_ty)
    s2 = tl.zeros((), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK_SIZE)

    for n in range(0, N):
        base = X + (n * C + c) * HW
        for start in range(0, HW, BLOCK_SIZE):
            idx = start + offs
            mask = idx < HW
            xv = tl.load(base + idx, mask=mask, other=0.0)
            s += tl.sum(xv, 0)
            s2 += tl.sum(xv * xv, 0)

    mean = s / total
    var = (s2 - total * mean * mean) / (total - 1)
    invstd = 1.0 / tl.sqrt(var + eps)

    for n in range(0, N):
        base = X + (n * C + c) * HW
        ybase = Y + (n * C + c) * HW
        for start in range(0, HW, BLOCK_SIZE):
            idx = start + offs
            mask = idx < HW
            x = tl.load(base + idx, mask=mask, other=0.0)
            y = (x - mean) * invstd * w + b
            y = tl.maximum(tl.minimum(y, alpha), -alpha)
            tl.store(ybase + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, alpha):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)
        self.alpha = alpha

    def forward(self, x):
        bn = self.batchnorm
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)

        weight = bn.weight
        bias = bn.bias
        eps = bn.eps
        alpha = self.alpha

        BLOCK_SIZE = 1024
        _bn2d_train_hardtanh_kernel[(C,)](
            x, y,
            weight, bias,
            eps, alpha,
            C, HW, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
