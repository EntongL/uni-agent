import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _view_as_complex_kernel(
    real_ptr,
    imag_ptr,
    out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    # out is a contiguous (total, 2) real buffer viewed as a (total,)
    # complex64 tensor. Element k is stored as [real[k], imag[k]] at
    # out[2k:2k+2], matching torch.view_as_complex(stack(real, imag, -1)).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, total, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        real = tl.load(real_ptr + offs, mask=mask, other=0.0)
        imag = tl.load(imag_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs * 2, real, mask=mask)
        tl.store(out_ptr + offs * 2 + 1, imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, real_shape, imag_shape):
        super().__init__()
        self.real = nn.Parameter(torch.randn(real_shape))
        self.imag = nn.Parameter(torch.randn(imag_shape))

    def forward(self, x):
        real = self.real.reshape(-1)
        imag = self.imag.reshape(-1)
        total = real.numel()
        out = torch.empty((total, 2), device=real.device, dtype=real.dtype)
        BLOCK = 1024
        grid = (256,)
        _view_as_complex_kernel[grid](real, imag, out, total, BLOCK=BLOCK)
        # Reinterpret the (total, 2) real buffer as a (total,) complex64 tensor.
        return out.view(torch.complex64)
