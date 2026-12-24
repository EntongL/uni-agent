import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(X, W, B, Out,
                           N,
                           eps,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)

    mean = tl.sum(x, 0) / N
    xmean = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xmean * xmean, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = (xmean * rstd) * w + b
    y = tl.where(mask, y, 1.0)

    # accumulate the product of the row's normalized values
    acc = tl.zeros((1,), dtype=x.dtype) + 1.0
    for i in range(0, N):
        yi = tl.sum(tl.where(offs == i, y, 0.0), 0)
        acc = acc * yi

    tl.store(Out + row, acc.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)
        self.eps = float(self.layer_norm.eps)

    def forward(self, x):
        N = x.shape[-1]
        x2d = x.reshape(-1, N)
        R = x2d.shape[0]
        out = torch.empty((R, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _layernorm_prod_kernel[(R,)](
            x2d, self.layer_norm.weight, self.layer_norm.bias, out,
            N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(x.shape[0], 1)
