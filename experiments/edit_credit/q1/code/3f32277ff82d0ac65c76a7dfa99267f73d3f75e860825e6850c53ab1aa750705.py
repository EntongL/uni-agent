import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    x = x * x

    mean = tl.sum(x, axis=0) / N
    xhat = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xhat * xhat, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    y = xhat * rstd * w + b
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        out = torch.empty_like(x2d)
        M, N = x2d.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        _layer_norm_kernel[(M,)](
            x2d, self.weight, self.bias, out,
            N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(orig_shape)
