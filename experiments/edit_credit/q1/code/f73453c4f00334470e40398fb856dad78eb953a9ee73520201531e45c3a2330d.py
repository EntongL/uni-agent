import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_bn3d_kernel(
    Xp, Yp,
    Gamma_p, Beta_p, RMean_p, RVar_p,
    N, C, H, W, D, k,
    BLOCK: tl.constexpr,
):
    nprog = tl.num_programs(0)
    total = N * C * H * W * D

    for base in tl.range(0, total, BLOCK * nprog):
        offs = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total

        m = offs % D
        t = offs // D
        l = t % W
        t = t // W
        k2 = t % H
        t = t // H
        j = t % C
        i = t // C

        # torch.roll(x, shifts=(k,k,k), dims=(0,1,2)) : out[i,j,k2,l,m] = x[wrap(i+k), j, wrap(k2+k), wrap(l+k), wrap(m+k)]
        si = (i + k) % N
        sk = (k2 + k) % H
        sl = (l + k) % W
        sm = (m + k) % D

        src = si * (C * H * W * D) + j * (H * W * D) + sk * (W * D) + sl * D + sm
        xv = tl.load(Xp + src, mask=mask)

        gamma = tl.load(Gamma_p + j, mask=mask)
        beta = tl.load(Beta_p + j, mask=mask)
        rmean = tl.load(RMean_p + j, mask=mask)
        rvar = tl.load(RVar_p + j, mask=mask)

        rstd = tl.rsqrt(rvar + 1e-5)
        yv = ((xv - rmean) * rstd) * gamma + beta

        tl.store(Yp + offs, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        bn = self.batchnorm
        x = x.contiguous()
        N, C, H, W, D = x.shape
        k = self.roll_amount
        out = torch.empty_like(x)

        # fixed grid of 128 programs, each loops tiles via tl.num_programs(0).
        # 128 * 512 = 65536 > 65535, so use 128 * 256 = 32768 lanes (safe).
        BLOCK = 256
        grid = (128,)
        _roll_bn3d_kernel[grid](
            x, out,
            bn.weight, bn.bias, bn.running_mean, bn.running_var,
            N, C, H, W, D, k,
            BLOCK=BLOCK,
        )
        return out
