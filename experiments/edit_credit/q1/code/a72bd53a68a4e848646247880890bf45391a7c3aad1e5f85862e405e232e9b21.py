import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(X, W, B, Out, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = X + row * N
    w_ptr = W
    b_ptr = B
    out_ptr = Out + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = x * x

    mean = tl.sum(x) / N
    diff = x - mean
    var = tl.sum(diff * diff) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + offs, mask=mask, other=1.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)

    y = diff * rstd * w + b
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = torch.ones(in_features)
        self.bias = torch.zeros(in_features)

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.in_features
        BLOCK_SIZE = triton.next_power_of_2(N)
        _layer_norm_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out, N, self.layer_norm_eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
