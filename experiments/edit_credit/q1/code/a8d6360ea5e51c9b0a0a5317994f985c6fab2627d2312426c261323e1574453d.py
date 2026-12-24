import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.sigmoid(x)
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _logical_and_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    result = (a != 0) & (b != 0)
    tl.store(out_ptr + offs, result.to(out_ptr.dtype.element_type), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        n_elements = x.numel()
        sig = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_kernel[grid](x, sig, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        y = torch.rand_like(sig)
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        _logical_and_kernel[grid](sig, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
