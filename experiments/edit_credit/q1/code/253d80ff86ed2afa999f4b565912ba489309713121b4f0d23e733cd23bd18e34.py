import torch
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(radii_ptr, out_ptr, start, end, steps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # number of elements in arange(start, end, step=steps)
    n = (end - start + steps - 1) // steps
    mask = offs < n
    angles = start + offs * steps
    radii = tl.load(radii_ptr + offs, mask=mask, other=0.0)
    result = radii * tl.exp(tl.cast(angles, tl.float32) * 1j)
    tl.store(out_ptr + offs * 2, tl.real(result), mask=mask)
    tl.store(out_ptr + offs * 2 + 1, tl.imag(result), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, start, end, steps):
        super(ModelNew, self).__init__()
        self.start = start
        self.end = end
        self.steps = steps

    def forward(self, x):
        n = (self.end - self.start + self.steps - 1) // self.steps
        out = torch.empty((n, 2), device=x.device, dtype=torch.float32)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _polar_kernel[grid](
            x, out, self.start, self.end, self.steps, BLOCK=BLOCK
        )
        return out
