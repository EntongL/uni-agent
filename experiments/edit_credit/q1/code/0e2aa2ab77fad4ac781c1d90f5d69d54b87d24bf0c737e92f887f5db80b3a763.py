import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_sum_kernel(X, W, B, OUT,
                          N,  # num_features (per-row length)
                          eps,
                          BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * N
    x = tl.load(base + offs, mask=mask, other=0.0)

    mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    y = (xc * rstd) * w + b
    row_sum = tl.sum(tl.where(mask, y, 0.0), 0)
    tl.store(OUT + row, row_sum)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_features)
        self._num_features = num_features

    def forward(self, x):
        x = x.contiguous()
        Bsz, N = x.shape
        out = torch.empty((Bsz,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        eps = self.layer_norm.eps
        _layernorm_sum_kernel[(Bsz,)](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            N, eps, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
