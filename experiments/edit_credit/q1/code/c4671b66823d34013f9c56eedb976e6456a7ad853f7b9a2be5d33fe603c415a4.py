import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_pad_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    seq_len, pad_size, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * seq_len
    w_row = weight_ptr
    b_row = bias_ptr
    out_row = out_ptr + row * (seq_len + 2 * pad_size)

    # Load the full row (seq_len elements)
    offs = tl.arange(0, BLOCK)
    mask = offs < seq_len
    x = tl.load(x_row + offs, mask=mask, other=0.0)

    # LayerNorm
    mean = tl.sum(x) / seq_len
    diff = x - mean
    var = tl.sum(diff * diff) / seq_len
    rstd = 1.0 / tl.sqrt(var + eps)
    y = diff * rstd

    w = tl.load(w_row + offs, mask=mask, other=1.0)
    b = tl.load(b_row + offs, mask=mask, other=0.0)
    y = y * w + b

    # Output layout: [pad, y, pad]
    # First pad_size elements are 0
    pad_offs = tl.arange(0, BLOCK)
    tl.store(out_row + pad_offs, tl.zeros([BLOCK], dtype=x.dtype), mask=pad_offs < pad_size)
    # Middle seq_len elements are y
    tl.store(out_row + pad_size + offs, y, mask=mask)
    # Last pad_size elements are 0
    tl.store(out_row + pad_size + seq_len + pad_offs, tl.zeros([BLOCK], dtype=x.dtype), mask=pad_offs < pad_size)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, padding_size, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.padding_size = padding_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        seq_len = self.normalized_shape
        pad_size = self.padding_size
        out = torch.empty((x.shape[0], seq_len + 2 * pad_size), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(seq_len)
        _layernorm_pad_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out,
            seq_len, pad_size, self.eps,
            BLOCK=BLOCK,
        )
        return out
