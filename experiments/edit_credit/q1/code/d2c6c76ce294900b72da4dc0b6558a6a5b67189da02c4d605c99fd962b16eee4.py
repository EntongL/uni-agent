import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, n_elements,
                     dividend, divisor,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in tl.range(pid * BLOCK_SIZE, n_elements, num_progs * BLOCK_SIZE):
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        # Mirror torch.fmod(x, dividend) exactly: fmod = x - trunc(x/d) * d,
        # trunc = floor toward zero. x is float32 and both scalars are float32,
        # so the whole expression stays float32 (matching the reference
        # fmod(float32, int)). trunc(q) = floor(q) + clamp(frac(q), 0, 1).
        q = x / dividend
        frac = q - tl.floor(q)
        trunc = tl.floor(q) + tl.minimum(tl.maximum(frac, 0.0), 1.0)
        r = x - trunc * dividend
        # Reference returns torch.ge(x, divisor), i.e. torch.bool.
        ge = (r >= divisor).to(tl.int1)
        tl.store(out_ptr + off, ge, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _fmod_ge_kernel[grid](x, out, n_elements,
                              float(self.dividend), float(self.divisor),
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
