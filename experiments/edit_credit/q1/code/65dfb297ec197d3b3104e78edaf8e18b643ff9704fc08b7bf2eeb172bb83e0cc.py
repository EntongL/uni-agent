import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, dividend, divisor, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    xf = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.float32)
    d = tl.full([1], dividend, dtype=xf.dtype)
    q = (xf // d).to(tl.float32)
    fmod_val = xf - d * q
    r = (fmod_val >= divisor).to(tl.int64)
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 64
        grid = ((n + BLOCK - 1) // BLOCK,)
        _fmod_ge_kernel[grid](x, out, self.dividend, self.divisor, n, BLOCK=BLOCK)
        return out
