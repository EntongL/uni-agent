import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    X, W, B, Y,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    s = x * x

    mean = tl.sum(s, axis=0) / N
    var = tl.sum(tl.square(s - mean), axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + cols, mask=mask, other=0.0)
    b = tl.load(B + cols, mask=mask, other=0.0)

    y = (s - mean) * rstd * w + b
    tl.store(Y + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = self.in_features
        BLOCK_SIZE = triton.next_power_of_2(N)
        _square_layernorm_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out,
            N, self.layer_norm_eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
