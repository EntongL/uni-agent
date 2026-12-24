import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    X, S, G, B, Y,
    N,
    eps,
    affine,
    SCALE,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    scale_val = tl.load(SCALE)
    x = tl.minimum(x, scale_val)

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    out = xc * rstd
    if affine:
        g = tl.load(G + cols, mask=mask, other=1.0)
        b = tl.load(B + cols, mask=mask, other=0.0)
        out = out * g + b
    tl.store(Y + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.scale = nn.Parameter(torch.tensor([2.0]))
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        M, N = x.shape
        y = torch.empty_like(x)
        block_size = triton.next_power_of_2(N)
        _layer_norm_kernel[(M,)](
            x, self.scale, self.weight, self.bias, y,
            N, self.eps, self.elementwise_affine, self.scale,
            BLOCK_SIZE=block_size,
        )
        return y
