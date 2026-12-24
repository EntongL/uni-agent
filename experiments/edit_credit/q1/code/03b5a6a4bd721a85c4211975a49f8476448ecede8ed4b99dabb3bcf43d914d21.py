import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _complex_sin_kernel(real_ptr, imag_ptr, out_ptr,
                         numel, BLOCK: tl.constexpr):
    # out_ptr points to a complex64 buffer; real part at even offsets,
    # imag part at odd offsets (interleaved), matching view_as_complex layout.
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < numel
        r = tl.load(real_ptr + offs, mask=mask, other=0.0)
        i = tl.load(imag_ptr + offs, mask=mask, other=0.0)
        # sin(a + bi) = sin(a)cosh(b) + i*cos(a)sinh(b)
        exp_i = tl.exp(i)
        exp_neg_i = tl.exp(-i)
        cosh_i = (exp_i + exp_neg_i) * 0.5
        sinh_i = (exp_i - exp_neg_i) * 0.5
        out_r = tl.sin(r) * cosh_i
        out_i = tl.cos(r) * sinh_i
        # write into interleaved complex buffer via float view
        tl.store(out_ptr + 2 * offs, out_r, mask=mask)
        tl.store(out_ptr + 2 * offs + 1, out_i, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
        shape = real.shape
        numel = real.numel()
        out_complex = torch.empty(shape, dtype=torch.complex64,
                                  device=real.device)
        out_view = out_complex.view(torch.float32)
        BLOCK = 1024
        grid = (256,)
        _complex_sin_kernel[grid](real, imag, out_view, numel,
                                  BLOCK=BLOCK, num_warps=4)
        return out_complex
