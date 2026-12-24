import torch
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(radii_ptr, real_ptr, imag_ptr, start, steps, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    angles = start + offs * steps
    radii = tl.load(radii_ptr + offs, mask=mask, other=0.0)
    a = tl.cast(angles, tl.float32)
    tl.store(real_ptr + offs, radii * tl.cos(a), mask=mask)
    tl.store(imag_ptr + offs, radii * tl.sin(a), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, start, end, steps):
        super(ModelNew, self).__init__()
        self.start = start
        self.end = end
        self.steps = steps

    def forward(self, x):
        n = int((self.end - self.start + self.steps - 1) // self.steps)
        real = torch.empty(n, device=x.device, dtype=torch.float32)
        imag = torch.empty(n, device=x.device, dtype=torch.float32)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _polar_kernel[grid](
            x, real, imag, self.start, self.steps, n, BLOCK=BLOCK
        )
        return torch.complex(real, imag)
