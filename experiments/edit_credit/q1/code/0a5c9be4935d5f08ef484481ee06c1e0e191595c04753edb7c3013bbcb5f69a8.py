import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_clamp_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    n,
    eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * n
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / n
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / n
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=1.0)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    y = (x - mean) * rstd * w + b
    y = tl.minimum(tl.maximum(y, 0.0), 1.0)
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            n = normalized_shape[-1]
        else:
            n = normalized_shape
        self.register_buffer("weight", torch.ones(n, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(n, dtype=torch.float32))
        self.eps = eps
        self.n = n

    def forward(self, x):
        out = torch.empty_like(x)
        n = self.n
        BLOCK = triton.next_power_of_2(n)
        grid = (x.shape[0],)
        _layernorm_clamp_kernel[grid](
            x,
            self.weight,
            self.bias,
            out,
            n,
            self.eps,
            BLOCK=BLOCK,
        )
        return out
