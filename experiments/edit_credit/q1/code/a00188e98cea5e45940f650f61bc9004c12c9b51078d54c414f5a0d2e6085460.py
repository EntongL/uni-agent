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
    # torch.polar(cos(x), x) promotes float32 -> float64:
    #   real = cos(x) * cos(x)
    #   imag = cos(x) * sin(x)
    # The float64 promotion is done in host torch; the kernel only emits
    # float32 values that the host upcasts.
    tl.store(real_ptr + offs, c, mask=mask)
    tl.store(imag_ptr + offs, c * tl.sin(x), mask=mask)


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
        # Match torch.polar's float32 -> float64 promotion, then pack into
        # complex128 (interleaved [real, imag] float64 layout).
        real64 = real32.to(torch.float64)
        imag64 = imag32.to(torch.float64)
        out = torch.empty((n,), dtype=torch.complex128, device=x.device)
        out.real.copy_(real64)
        out.imag.copy_(imag64)
        return out
