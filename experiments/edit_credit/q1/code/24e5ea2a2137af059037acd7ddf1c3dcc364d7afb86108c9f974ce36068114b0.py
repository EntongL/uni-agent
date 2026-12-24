import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                           seq_len, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # Load the full row
    cols = tl.arange(0, BLOCK)
    mask = cols < seq_len
    x = tl.load(x_ptr + row * seq_len + cols, mask=mask, other=0.0)

    # LayerNorm
    mean = tl.sum(x) / seq_len
    diff = x - mean
    var = tl.sum(diff * diff) / seq_len
    rstd = 1.0 / tl.sqrt(var + eps)
    y = diff * rstd

    # Apply weight and bias
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = y * w + b

    # Product along dim=1
    result = tl.prod(y, axis=0)

    # Store result (keepdim=True, so shape is [batch, 1])
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.seq_len = normalized_shape[0] if isinstance(normalized_shape, tuple) else normalized_shape
        self.weight = nn.Parameter(torch.ones(self.seq_len))
        self.bias = nn.Parameter(torch.zeros(self.seq_len))
        self.eps = 1e-5

    def forward(self, x):
        out = torch.empty(x.shape[0], 1, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(self.seq_len)
        _layernorm_prod_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out,
            self.seq_len, self.eps,
            BLOCK=BLOCK,
        )
        return out
