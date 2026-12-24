import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_pow_kernel(X_ptr, OUT_ptr, exp_factor, n_elements,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    # sigmoid: 1 / (1 + exp(-x))
    sigmoid_x = 1.0 / (1.0 + tl.exp(-x))
    # pow via exp(factor * log(sigmoid_x))
    result = tl.exp(exp_factor * tl.log(sigmoid_x))
    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exp_factor):
        super().__init__()
        self.exp_factor = exp_factor

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_pow_kernel[grid](x_flat, out, self.exp_factor, n_elements,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x_shape)
