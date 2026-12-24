import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_sum_kernel(
    X, W, B, OUT,
    N,            # num_features (last dim, contiguous)
    stride_xm,    # row stride of x
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    base = X + row * stride_xm
    x = tl.load(base + offs, mask=mask, other=0.0)

    # mean / var over features
    mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)

    y = xc * rstd * w + b
    s = tl.sum(y, 0)
    tl.store(OUT + row, s)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_features)
        self._num_features = num_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        weight = self.layer_norm.weight
        bias = self.layer_norm.bias
        eps = self.layer_norm.eps

        out = torch.empty((M,), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(N)
        _ln_sum_kernel[(M,)](
            x, weight, bias, out,
            N,
            x.stride(0),
            eps,
            BLOCK_N=BLOCK_N,
        )
        return out
