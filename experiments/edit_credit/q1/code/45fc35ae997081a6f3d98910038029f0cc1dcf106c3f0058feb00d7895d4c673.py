import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _view_as_complex_kernel(real_ptr, imag_ptr, out_ptr, n_elements,
                             BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        real = tl.load(real_ptr + offs, mask=mask)
        imag = tl.load(imag_ptr + offs, mask=mask)
        # Pack real + imag into a complex64 value (IEEE-754 float64 layout:
        # lower 32 bits = real, upper 32 bits = imag).
        r_bits = real.to(tl.int32, bitcast=True)
        i_bits = imag.to(tl.int32, bitcast=True)
        combined = (i_bits.to(tl.int64) << 32) | r_bits.to(tl.int64)
        c64 = combined.to(tl.float64, bitcast=True)
        c64 = c64.to(tl.complex64)
        tl.store(out_ptr + offs, c64, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, real_shape, imag_shape):
        super().__init__()
        self.real = nn.Parameter(torch.randn(real_shape))
        self.imag = nn.Parameter(torch.randn(imag_shape))

    def forward(self, x):
        n_elements = self.real.numel()
        real_flat = self.real.reshape(-1)
        imag_flat = self.imag.reshape(-1)
        out = torch.empty(n_elements, device=self.real.device,
                          dtype=torch.complex64)
        BLOCK = 1024
        _view_as_complex_kernel[(256,)](
            real_flat, imag_flat, out, n_elements,
            BLOCK=BLOCK,
        )
        return out.reshape(self.real.shape)
