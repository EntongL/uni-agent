import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr)
    out = tl.where(x > 0, x, w * x)
    tl.store(out_ptr + offs, out, mask=mask)


def _apply_prelu(x, weight, BLOCK_SIZE: tl.constexpr):
    out = torch.empty_like(x)
    n = x.numel()
    if weight.numel() == 1:
        w = weight.reshape(1)
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _prelu_kernel[grid](x, w, out, n, BLOCK_SIZE=BLOCK_SIZE)
    else:
        out = torch.nn.functional.prelu(x, weight)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        x = _apply_prelu(x, self.prelu1.weight, 1024)
        x = _apply_prelu(x, self.prelu2.weight, 1024)
        return x
