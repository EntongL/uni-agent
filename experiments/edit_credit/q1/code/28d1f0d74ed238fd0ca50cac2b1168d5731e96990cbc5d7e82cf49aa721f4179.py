import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(base + cols, mask=mask, other=0.0)
    # torch.remainder(x, 5): result has same sign as divisor (5), i.e. always >= 0
    # remainder = x - floor(x / 5) * 5
    x = x - tl.math.floor(x / 5.0) * 5.0
    mean = tl.sum(x) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = (x - mean) * rstd * w + b
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps, elementwise_affine=True):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            n = normalized_shape[0]
        else:
            n = normalized_shape
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.register_buffer("weight", torch.ones(n, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(n, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.shape[-1]
        grid = (x.shape[0],)
        _layer_norm_kernel[grid](
            x, self.weight, self.bias, out,
            n, self.eps,
            BLOCK=triton.next_power_of_2(n),
        )
        return out
