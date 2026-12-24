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

    # LayerNorm
    mean = tl.sum(x) / seq_len
    centered = x - mean
    var = tl.sum(centered * centered) / seq_len
    rstd = 1.0 / tl.sqrt(var + eps)
    y = centered * rstd * w + b

    # Product along dim=1
    result = tl.prod(y, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)

    def forward(self, x):
        seq_len = x.shape[1]
        weight = self.layer_norm.weight
        bias = self.layer_norm.bias
        eps = self.layer_norm.eps

        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        BLOCK = 128
        _layernorm_prod_kernel[(x.shape[0],)](
            x, weight, bias, out, seq_len, eps, BLOCK=BLOCK
        )
        return out.unsqueeze(-1)
