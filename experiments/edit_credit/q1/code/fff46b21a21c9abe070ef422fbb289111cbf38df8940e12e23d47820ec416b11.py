import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_leakyrelu_kernel(
    X, W, B, OUT,
    eps, alpha,
    C, HW, NHW, count,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)

    # ---- pass 1: per-channel mean / unbiased var over N*HW ----
    s_acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    q_acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for i in tl.range(0, NHW, BLOCK):
        k = i + tl.arange(0, BLOCK)
        kmask = k < NHW
        n = k // HW
        hw = k - n * HW
        off = (n * C + c) * HW + hw
        x = tl.load(X + off, mask=kmask, other=0.0)
        s_acc += x
        q_acc += x * x
    s = tl.sum(s_acc)
    q = tl.sum(q_acc)
    mean = s / count
    var = (q - s * s / count) / (count - 1)
    inv_std = tl.rsqrt(var + eps)

    w = tl.load(W + c)
    b = tl.load(B + c)

    # ---- pass 2: normalize + leakyrelu, write back ----
    for i in tl.range(0, NHW, BLOCK):
        k = i + tl.arange(0, BLOCK)
        kmask = k < NHW
        n = k // HW
        hw = k - n * HW
        off = (n * C + c) * HW + hw
        x = tl.load(X + off, mask=kmask, other=0.0)
        y = w * (x - mean) * inv_std + b
        y = tl.maximum(y, 0.0) + alpha * tl.minimum(y, 0.0)
        tl.store(OUT + off, y, mask=kmask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)
        self.alpha = alpha

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        NHW = N * HW  # count per channel
        x = x.contiguous()
        out = torch.empty_like(x)
        eps = self.batchnorm.eps

        _bn2d_leakyrelu_kernel[(C,)](
            x, self.batchnorm.weight, self.batchnorm.bias, out,
            eps, self.alpha,
            C, HW, NHW, NHW,
            BLOCK=1024,
        )
        return out
