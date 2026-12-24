import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_row_sum_kernel(
    X, W, B, OUT,
    F,              # num_features (runtime int)
    eps,
    BLOCK_F: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_F)
    mask = offs < F
    base = X + row * F
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    # biased (population) mean and variance over features
    mean = tl.sum(x, axis=0) / F
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / F
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)

    y = xc * rstd * w + b
    y = tl.where(mask, y, 0.0)
    s = tl.sum(y, axis=0)

    obase = OUT + row
    tl.store(obase, s)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super(ModelNew, self).__init__()
        self.layer_norm = nn.LayerNorm(num_features)
        self._num_features = num_features

    def forward(self, x):
        x = x.contiguous()
        B, F = x.shape
        ln = self.layer_norm
        weight = ln.weight
        bias = ln.bias
        eps = ln.eps

        out = torch.empty((B,), device=x.device, dtype=torch.float32)

        BLOCK_F = triton.next_power_of_2(F)
        _ln_row_sum_kernel[(B,)](
            x, weight, bias, out,
            F,
            eps,
            BLOCK_F=BLOCK_F,
        )
        return out
