import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_channel_stats_kernel(X, mean_out, var_out,
                               C, HW, N,
                               BLOCK_SIZE: tl.constexpr):
    # One program per channel c.  Accumulates sum and sum-of-squares over the
    # full (N, H, W) batch for that channel.  X layout (N, C, H, W) contiguous:
    # element (n, c, hw) is at (n*C + c)*HW + hw.
    c = tl.program_id(0)
    total = N * HW
    s = tl.zeros((), dtype=X.dtype.element_ty)
    s2 = tl.zeros((), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, total, BLOCK_SIZE):
        idx = start + offs
        mask = idx < total
        nprime = idx // HW
        hw = idx % HW
        off = (nprime * C + c) * HW + hw
        xv = tl.load(X + off, mask=mask, other=0.0)
        s += tl.sum(xv, 0)
        s2 += tl.sum(xv * xv, 0)
    mean = s / total
    var = (s2 - total * mean * mean) / (total - 1)
    tl.store(mean_out + c, mean)
    tl.store(var_out + c, var)


@triton.jit
def _bn2d_train_hardtanh_kernel(X, Y, mean_buf, var_buf,
                                weight, bias,
                                eps, alpha,
                                C, HW,
                                BLOCK_SIZE: tl.constexpr):
    # X is contiguous (N, C, H, W).  Each program handles one (n, c) plane and
    # loops over its HW spatial elements.
    #
    # PyTorch BatchNorm2d in TRAIN mode normalizes each channel using the batch
    # statistics (mean/var over the N*H*W elements of that channel), then applies
    # affine weight/bias, then hardtanh clamps to [-alpha, alpha]:
    #   y = (x - mean_c) / sqrt(var_c + eps) * weight[c] + bias[c]
    # where var_c is the unbiased (N-1) denominator variance, matching torch.
    n = tl.program_id(0)
    c = tl.program_id(1)

    mean = tl.load(mean_buf + c)
    var = tl.load(var_buf + c)
    w = tl.load(weight + c)
    b = tl.load(bias + c)

    invstd = 1.0 / tl.sqrt(var + eps)

    base = X + (n * C + c) * HW
    ybase = Y + (n * C + c) * HW

    offs = tl.arange(0, BLOCK_SIZE)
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

        mean_buf = torch.empty(C, device=x.device, dtype=x.dtype)
        var_buf = torch.empty(C, device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        _bn2d_channel_stats_kernel[(C,)](
            x, mean_buf, var_buf,
            C, HW, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        _bn2d_train_hardtanh_kernel[(N, C)](
            x, y, mean_buf, var_buf,
            weight, bias,
            eps, alpha,
            C, HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
