import torch
import triton
import triton.language as tl


@triton.jit
def _cos_polar_kernel(x_ptr, real_ptr, imag_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.cos(x)
    # Reference: x = cos(x); return polar(x, x) = x * exp(i * x)
    #   real = cos(x) * cos(cos(x))
    #   imag = cos(x) * sin(cos(x))
    # All float32; torch.polar on float32 inputs returns complex64.
    tl.store(real_ptr + offs, c * tl.cos(c), mask=mask)
    tl.store(imag_ptr + offs, c * tl.sin(c), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        real32 = torch.empty((n,), dtype=torch.float32, device=x.device)
        imag32 = torch.empty((n,), dtype=torch.float32, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _cos_polar_kernel[grid](x, real32, imag32, n, BLOCK=BLOCK)
        # Pack the float32 real/imag halves into a complex64 tensor.
        out = torch.empty((n,), dtype=torch.complex64, device=x.device)
        out.real.copy_(real32)
        out.imag.copy_(imag32)
        return out
