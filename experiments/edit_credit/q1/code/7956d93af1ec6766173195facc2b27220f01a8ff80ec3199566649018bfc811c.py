import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_rand_like_logical_and_kernel(x_ptr, rand_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    sig = tl.sigmoid(x)
    r = tl.load(rand_ptr + offs, mask=mask)
    result = (sig != 0) & (r != 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        n_elements = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        rand_vals = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        rand_vals.uniform_()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_rand_like_logical_and_kernel[grid](x, rand_vals, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
