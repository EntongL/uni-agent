import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_square_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    out_base = out_ptr + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=0.0)
    xsq = x * x

    mean = tl.sum(xsq, axis=0) / N
    xc = tl.where(mask, xsq - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)

    y = xc * rstd * w + b
    tl.store(out_base + offs, y, mask=mask)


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
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        _layer_norm_square_kernel[(M,)](
            x,
            self.weight,
            self.bias,
            out,
            N,
            self.layer_norm_eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
