import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_hardtanh_kernel(X, Y,
                          running_mean, running_var, weight, bias,
                          eps, alpha,
                          C, HW,
                          BLOCK_SIZE: tl.constexpr):
    # X is contiguous (N, C, H, W).  Each program handles one (n, c) plane and
    # loops over its HW spatial elements.
    #
    # PyTorch BatchNorm2d in eval mode uses the running statistics with the
    # standard formula:
    #   y = (x - running_mean[c]) / sqrt(running_var[c] + eps) * weight[c] + bias[c]
    # then hardtanh clamps to [-alpha, alpha].
    n = tl.program_id(0)
    c = tl.program_id(1)

    rm = tl.load(running_mean + c)
    rv = tl.load(running_var + c)
    w = tl.load(weight + c)
    b = tl.load(bias + c)

    # invstd = 1 / sqrt(var + eps), matching torch's eval-mode normalization.
    invstd = 1.0 / tl.sqrt(rv + eps)

    base = X + (n * C + c) * HW
    ybase = Y + (n * C + c) * HW

    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, HW, BLOCK_SIZE):
        idx = start + offs
        mask = idx < HW
        x = tl.load(base + idx, mask=mask, other=0.0)
        y = (x - rm) * invstd * w + b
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

        running_mean = bn.running_mean
        running_var = bn.running_var
        weight = bn.weight
        bias = bn.bias
        eps = bn.eps
        alpha = self.alpha

        BLOCK_SIZE = 1024
        grid = (N, C)
        _bn2d_hardtanh_kernel[grid](
            x, y,
            running_mean, running_var, weight, bias,
            eps, alpha,
            C, HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
