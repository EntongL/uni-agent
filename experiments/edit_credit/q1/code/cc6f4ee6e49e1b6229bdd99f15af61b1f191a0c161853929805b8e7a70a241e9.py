import torch
import triton
import triton.language as tl


@triton.jit
def _rem_bernoulli_kernel(X, OUT, divisor, probability, n_elements, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # torch.remainder: floor-based, r = x - divisor * floor(x / divisor)
    xf = x.to(tl.float32)
    dv = divisor.to(tl.float32)
    q = tl.floor(xf / dv)
    r = xf - dv * q
    p = r * probability.to(tl.float32)
    rnd = tl.rand(base + tl.arange(0, BLOCK_SIZE))
    out = (rnd < p)
    tl.store(OUT + offs, out.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, probability):
        super().__init__()
        self.divisor = divisor
        self.probability = probability

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rem_bernoulli_kernel[grid](
            x, out, self.divisor, self.probability, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
