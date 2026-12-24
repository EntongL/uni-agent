import torch
import triton
import triton.language as tl


@triton.jit
def _cos_polar_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.cos(x)
    # torch.polar(abs, angle) = abs * (cos(angle) + i * sin(angle))
    # here abs = cos(x), angle = x
    real = c * tl.cos(x)
    imag = c * tl.sin(x)
    # complex128 is interleaved [real, imag, real, imag, ...] in memory
    tl.store(out_ptr + 2 * offs, real, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, imag, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        x64 = x.to(torch.float64).contiguous()
        buf = torch.empty((2 * n,), dtype=torch.float64, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _cos_polar_kernel[grid](x64, buf, n, BLOCK=BLOCK)
        return buf.view(torch.complex128)
