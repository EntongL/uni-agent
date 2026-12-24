import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _complex_sin_kernel(real_ptr, imag_ptr, out_ptr,
                         numel, BLOCK: tl.constexpr):
    # out_ptr points to a complex64 buffer viewed as float32 (interleaved
    # real/imag). Element n lives at float offsets 2*n (real) and 2*n+1 (imag).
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
        base = offs * 2
        tl.store(out_ptr + base, out_r, mask=mask)
        tl.store(out_ptr + base + 1, out_i, mask=mask)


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
        BLOCK = 128
        grid = (256,)
        _complex_sin_kernel[grid](real, imag, out_view, numel,
                                  BLOCK=BLOCK, num_warps=4)
        return out_complex
