import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_fmod_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    mean = tl.sum(x) / N
    diff = x - mean
    var = tl.sum(diff * diff) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = (x - mean) * rstd * w + b
    # fmod(y, 2.0) = y - 2.0 * trunc(y / 2.0)
    half = y * 0.5
    trunc = tl.where(y >= 0, tl.floor(half), tl.ceil(half))
    y = y - 2.0 * trunc
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps, elementwise_affine):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            self.normalized_shape = tuple(normalized_shape)
        else:
            self.normalized_shape = (normalized_shape,)
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        self.bias = nn.Parameter(torch.zeros(self.normalized_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.normalized_shape[-1]
        rows = x.numel() // N
        BLOCK_N = triton.next_power_of_2(N)
        _layernorm_fmod_kernel[(rows,)](
            x, self.weight, self.bias, out,
            N, self.eps,
            BLOCK_N=BLOCK_N,
        )
        return out
