import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    X, SUM, SUMSQ,
    C, HW, NHW,
    CH,  # chunk size per program (in k units)
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    s = tl.program_id(1)
    k0 = s * CH

    n_acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    sq_acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for i in tl.range(0, CH, BLOCK):
        k = k0 + i + tl.arange(0, BLOCK)
        kmask = k < NHW
        n = k // HW
        hw = k - n * HW
        off = (n * C + c) * HW + hw
        x = tl.load(X + off, mask=kmask, other=0.0)
        n_acc += x
        sq_acc += x * x
    tl.atomic_add(SUM + c, tl.sum(n_acc))
    tl.atomic_add(SUMSQ + c, tl.sum(sq_acc))


@triton.jit
def _bn_apply_kernel(
    X, SUM, SUMSQ, W, B, OUT,
    eps, alpha,
    C, HW, count,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    hw0 = tl.program_id(0) * BLOCK_HW
    n = tl.program_id(1)

    c = tl.arange(0, BLOCK_C)
    hw = tl.arange(0, BLOCK_HW)
    cmask = c < C

    s = tl.load(SUM + c, mask=cmask, other=0.0)
    sq = tl.load(SUMSQ + c, mask=cmask, other=0.0)
    mean = s / count
    var = (sq - s * s / count) / (count - 1)
    inv_std = tl.rsqrt(var + eps)
    w = tl.load(W + c, mask=cmask, other=0.0)
    b = tl.load(B + c, mask=cmask, other=0.0)

    off = (n * C + c[None, :]) * HW + (hw0 + hw[:, None])
    x = tl.load(X + off, mask=cmask[None, :], other=0.0)
    y = w[None, :] * (x - mean[None, :]) * inv_std[None, :] + b[None, :]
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
        NHW = N * HW  # count per channel
        x = x.contiguous()
        out = torch.empty_like(x)
        dev = x.device
        eps = self.batchnorm.eps

        sum_buf = torch.zeros(C, device=dev, dtype=x.dtype)
        sumsq_buf = torch.zeros(C, device=dev, dtype=x.dtype)

        BLOCK = 128
        # chunk per program; choose so grid stays small
        n_prog = 8
        CH = triton.cdiv(NHW, n_prog)
        CH = ((CH + BLOCK - 1) // BLOCK) * BLOCK  # multiple of BLOCK
        n_split = triton.cdiv(NHW, CH)
        _bn_reduce_kernel[(C, n_split)](
            x, sum_buf, sumsq_buf,
            C, HW, NHW, CH,
            BLOCK=BLOCK,
        )

        BLOCK_HW = 32
        _bn_apply_kernel[(HW // BLOCK_HW, N)](
            x, sum_buf, sumsq_buf, self.batchnorm.weight, self.batchnorm.bias, out,
            eps, self.alpha,
            C, HW, NHW,
            BLOCK_C=triton.next_power_of_2(C),
            BLOCK_HW=BLOCK_HW,
        )
        return out
