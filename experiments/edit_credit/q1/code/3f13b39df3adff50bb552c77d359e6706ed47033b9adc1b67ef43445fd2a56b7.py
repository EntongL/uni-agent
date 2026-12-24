import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_silu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # tanh via exp: tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    two_x = 2.0 * x
    e = tl.exp(two_x)
    tanh_x = (e - 1.0) / (e + 1.0)
    # silu(t) = t / (1 + e^{-t}) = t * sigmoid(t)
    exp_neg = tl.exp(-tanh_x)
    sig = 1.0 / (1.0 + exp_neg)
    y = tanh_x * sig
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_silu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
