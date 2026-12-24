import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_kernel(real_ptr, imag_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for offset in range(pid * BLOCK, n_elements, tl.num_programs(0) * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        r = tl.load(real_ptr + offs, mask=mask)
        i = tl.load(imag_ptr + offs, mask=mask)
        tl.store(out_ptr + offs * 2, r, mask=mask)
        tl.store(out_ptr + offs * 2 + 1, i, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, real_shape, imag_shape):
        super().__init__()
        self.real = nn.Parameter(torch.randn(real_shape))
        self.imag = nn.Parameter(torch.randn(imag_shape))

    def forward(self, x):
        x = torch.ceil(x)
        n = x.numel()
        stacked = torch.empty(x.shape + (2,), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _stack_kernel[grid](self.real, self.imag, stacked, n, BLOCK=BLOCK)
        return torch.view_as_complex(stacked)
