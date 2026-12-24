import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_view_as_complex_kernel(
    real_ptr,
    imag_ptr,
    out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    # out is a contiguous (total, 2) real buffer that will be viewed as a
    # (total,) complex64 tensor. Element k is stored as
    # [ceil(real[k]), ceil(imag[k])] at out[2k:2k+2].
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, total, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        real = tl.load(real_ptr + offs, mask=mask, other=0.0)
        imag = tl.load(imag_ptr + offs, mask=mask, other=0.0)
        real_c = tl.ceil(real)
        imag_c = tl.ceil(imag)
        tl.store(out_ptr + offs * 2, real_c, mask=mask)
        tl.store(out_ptr + offs * 2 + 1, imag_c, mask=mask)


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
        _ceil_view_as_complex_kernel[grid](real, imag, out, total, BLOCK=BLOCK)
        # Reinterpret the (total, 2) real buffer as a (total,) complex64 tensor,
        # matching the reference's view_as_complex output shape and values.
        return out.view(torch.complex64)
