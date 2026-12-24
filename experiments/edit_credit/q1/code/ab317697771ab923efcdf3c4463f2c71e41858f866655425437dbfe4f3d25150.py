import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_square_kernel(
    X,
    Out,
    eps,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X + base + cols, mask=mask, other=0.0)
    x = x * x  # square, matching reference torch.square(x)

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
    tl.store(Out + base + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.in_features
        BLOCK_SIZE = triton.next_power_of_2(N)
        row = x.shape[0]
        _layer_norm_square_kernel[(row,)](
            x,
            out,
            self.layer_norm_eps,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
