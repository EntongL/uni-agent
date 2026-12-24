import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_gelu_cumprod_kernel(x_ptr, out_ptr, seq_length, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < seq_length
    x = tl.load(x_ptr + row * seq_length + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    softmax = exp / tl.sum(exp, axis=0)
    # GELU (tanh approximation)
    gelu = 0.5 * softmax * (1.0 + tl.math.tanh(0.7978845608028654 * (softmax + 0.044715 * softmax * softmax * softmax)))
    # cumulative product along the row
    cumprod = tl.cumprod(gelu, axis=0)
    tl.store(out_ptr + row * seq_length + offs, cumprod, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        seq_length = x.shape[1]
        BLOCK = triton.next_power_of_2(seq_length)
        _softmax_gelu_cumprod_kernel[(x.shape[0],)](x, out, seq_length, BLOCK=BLOCK)
        return out
