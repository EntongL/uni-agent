import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _complex_sin_kernel(real_ptr, imag_ptr, out_ptr,
                         numel, BLOCK: tl.constexpr):
    # out_ptr is a float32 buffer of size 2*numel.
    # real part written to [0, numel), imag part to [numel, 2*numel).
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
        tl.store(out_ptr + offs, out_r, mask=mask)
        tl.store(out_ptr + numel + offs, out_i, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
        shape = real.shape
        numel = real.numel()
        buf = torch.empty(2 * numel, dtype=torch.float32, device=real.device)
        BLOCK = 1024
        grid = (256,)
        _complex_sin_kernel[grid](real, imag, buf, numel,
                                  BLOCK=BLOCK, num_warps=4)
        # buf layout: [real(0..numel), imag(numel..2numel)] -> (2, *shape)
        # move the size-2 dim to the end so view_as_complex pairs (real, imag)
        stacked = buf.view(2, *shape).permute(*range(1, len(shape) + 1), 0)
        stacked = stacked.contiguous()
        return torch.view_as_complex(stacked)
