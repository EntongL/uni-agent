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
    result = real + 1j * imag
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((n,), dtype=torch.complex64, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _cos_polar_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
