import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_sum_kernel(
    Xp, Wp, Bp, Op,
    nf,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < nf

    base = Xp + row * nf
    x = tl.load(base + offs, mask=mask, other=0.0)
    w = tl.load(Wp + offs, mask=mask, other=0.0)
    b = tl.load(Bp + offs, mask=mask, other=0.0)

    mean = tl.sum(x, 0) / nf
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / nf
    rstd = 1.0 / tl.sqrt(var + eps)

    xn = xc * rstd
    y = xn * w + b
    s = tl.sum(tl.where(mask, y, 0.0), 0)

    Op += row
    tl.store(Op, s)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_features)
        self._nf = num_features
        self._eps = self.layer_norm.eps

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        nf = self._nf
        out = torch.empty((B,), device=x.device, dtype=x.dtype)

        # next power of two >= nf, capped sensibly
        BLOCK_N = triton.next_power_of_2(nf)
        _ln_sum_kernel[(B,)](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            nf, self._eps,
            BLOCK_N=BLOCK_N,
        )
        return out
