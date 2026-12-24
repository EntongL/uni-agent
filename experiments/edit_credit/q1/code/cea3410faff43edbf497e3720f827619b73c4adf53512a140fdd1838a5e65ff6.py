import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(X, OTHER, OUT,
                   W, Bias, RMean, RVar,
                   C, N, eps, momentum, is_training,
                   BLK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    offs = tl.arange(0, BLK)
    mask = offs < N

    x = tl.load(X + ((b * C + c) * N) + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)

    if is_training:
        s1 = tl.sum(x, axis=0)
        s2 = tl.sum(x * x, axis=0)
        mean = s1 / N
        var = s2 / N - mean * mean
        inv_std = tl.rsqrt(var + eps)
    else:
        mean = RMean
        var = RVar
        inv_std = tl.rsqrt(var + eps)

    bn = (x - mean) * inv_std * W + Bias

    bi = bn.to(tl.int32)
    o = tl.load(OTHER + ((b * C + c) * N) + offs, mask=mask, other=0.0)
    oi = o.to(tl.int32)
    r = (bi ^ oi).to(tl.float32)

    tl.store(OUT + ((b * C + c) * N) + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, C, H, Wd = x.shape
        N = H * Wd
        out = torch.empty_like(x)
        eps = self.batch_norm.eps
        momentum = self.batch_norm.momentum
        is_training = self.batch_norm.training

        wv = self.batch_norm.weight.tolist()
        bv = self.batch_norm.bias.tolist()
        rm = self.batch_norm.running_mean.tolist()
        rv = self.batch_norm.running_var.tolist()

        for c in range(C):
            _bn_xor_kernel[(B, 1)](
                x, self.other, out,
                wv[c], bv[c], rm[c], rv[c],
                C, N, eps, momentum, is_training,
                BLK=triton.next_power_of_2(N),
            )

        if is_training:
            xv = x.view(B, C, N)
            m = xv.mean(dim=(0, 2))
            v = xv.var(dim=(0, 2), unbiased=False)
            with torch.no_grad():
                self.batch_norm.running_mean.mul_(1 - momentum).add_(m, alpha=momentum)
                self.batch_norm.running_var.mul_(1 - momentum).add_(v, alpha=momentum)

        return out
