import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                           seq_len, eps):
    row = tl.program_id(0)
    cols = tl.arange(0, 256)
    mask = cols < seq_len
    x = tl.load(x_ptr + row * seq_len + cols, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / seq_len
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / seq_len
    rstd = 1.0 / tl.sqrt(var + eps)
    y = diff * rstd

    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = y * w + b

    result = tl.prod(y, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        eps = self.layer_norm.eps

        weight = self.layer_norm.weight
        bias = self.layer_norm.bias

        out = torch.empty(batch_size, 1, device=x.device, dtype=x.dtype)

        _layernorm_prod_kernel[(batch_size,)](
            x, weight, bias, out,
            seq_len, eps,
        )

        return out
