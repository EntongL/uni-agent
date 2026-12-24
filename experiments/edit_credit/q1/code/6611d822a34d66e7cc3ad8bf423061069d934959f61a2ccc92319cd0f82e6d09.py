import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_amax_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    seq_length,
    eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < seq_length
    x = tl.load(x_ptr + row * seq_length + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / seq_length
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / seq_length
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=1.0)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    y = (x - mean) * rstd * w + b
    y = tl.where(mask, y, float('-inf'))
    amax = tl.max(y)
    tl.store(out_ptr + row, amax)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        shape = normalized_shape[0] if isinstance(normalized_shape, (tuple, list)) else normalized_shape
        self.normalized_shape = shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape))

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        seq_length = self.normalized_shape
        BLOCK = triton.next_power_of_2(seq_length)
        _layernorm_amax_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out,
            seq_length, self.eps,
            BLOCK=BLOCK,
        )
        return out
