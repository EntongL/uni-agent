import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_clamp_kernel(
    X, Y, W, B,
    scale_ptr,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    scale_val = tl.load(scale_ptr)
    x = tl.minimum(x, scale_val)

    mean = tl.sum(x, axis=0) / N
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)

    y = (x - mean) * rstd * w + b
    tl.store(Y + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.scale = nn.Parameter(torch.tensor([2.0]))

    def forward(self, x):
        y = torch.empty_like(x)
        N = self.num_features
        BLOCK_SIZE = triton.next_power_of_2(N)
        _layernorm_clamp_kernel[(x.shape[0],)](
            x, y, self.weight, self.bias, self.scale,
            N, self.eps, BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
