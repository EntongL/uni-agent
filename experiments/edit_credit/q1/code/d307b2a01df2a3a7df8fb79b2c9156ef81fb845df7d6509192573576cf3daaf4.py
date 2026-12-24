import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_complex_kernel(real_ptr, imag_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, nprog * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        real_vals = tl.load(real_ptr + idx, mask=mask)
        imag_vals = tl.load(imag_ptr + idx, mask=mask)
        tl.store(out_ptr + 2 * idx, real_vals, mask=mask)
        tl.store(out_ptr + 2 * idx + 1, imag_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, real_shape, imag_shape):
        super().__init__()
        self.real = nn.Parameter(torch.randn(real_shape))
        self.imag = nn.Parameter(torch.randn(imag_shape))

    def forward(self, x):
        shape = self.real.shape
        n = self.real.numel()
        stacked = torch.empty(shape[:-1] + (shape[-1] * 2,), dtype=self.real.dtype,
                              device=self.real.device)
        BLOCK = 1024
        grid = (256,)
        _stack_complex_kernel[grid](self.real, self.imag, stacked, n, BLOCK=BLOCK)
        complex_shape = list(shape[:-1])
        complex_shape[-1] = shape[-1]
        complex_tensor = stacked.view(complex_shape).view(torch.complex64)
        return complex_tensor
