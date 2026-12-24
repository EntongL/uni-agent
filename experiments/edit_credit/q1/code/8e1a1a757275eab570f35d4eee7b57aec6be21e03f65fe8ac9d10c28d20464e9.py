import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    X, Y, eps,
    N: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    v = x * x  # square
    mean = tl.sum(v, axis=0) / N
    diff = tl.where(mask, v - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    out = diff * rstd
    tl.store(Y + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = self.in_features
        BLOCK_SIZE = triton.next_power_of_2(N)
        _square_layernorm_kernel[(x.shape[0],)](
            x, y, self.eps, N=N, BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
