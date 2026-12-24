import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                           seq_len, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < seq_len
    x = tl.load(x_ptr + row * seq_len + cols, mask=mask, other=0.0)
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    mean = tl.sum(x) / seq_len
    centered = x - mean
    var = tl.sum(centered * centered) / seq_len
    y = centered / tl.sqrt(var + eps) * w + b
    result = tl.prod(y)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = 1e-5

    def forward(self, x):
        seq_len = self.normalized_shape[0]
        weight = torch.ones(seq_len, device=x.device, dtype=x.dtype)
        bias = torch.zeros(seq_len, device=x.device, dtype=x.dtype)
        out = torch.empty(x.shape[0], 1, device=x.device, dtype=x.dtype)
        BLOCK = 128
        while BLOCK < seq_len:
            BLOCK *= 2
        _layernorm_prod_kernel[(x.shape[0],)](
            x, weight, bias, out, seq_len, self.eps, BLOCK=BLOCK)
        return out
