import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(Xp, Op, d, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(Xp + offs, mask=mask)
    xd = x / d
    f = tl.floor(xd)
    r = x - d * f
    r = tl.where(mask, r, 1.0)
    y = 1.0 / tl.sqrt(r)
    tl.store(Op + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1)
        d = float(self.dividend)
        out = torch.empty_like(x2d)
        n_elem = x2d.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _rem_rsqrt_kernel[grid](x2d, out, d, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
