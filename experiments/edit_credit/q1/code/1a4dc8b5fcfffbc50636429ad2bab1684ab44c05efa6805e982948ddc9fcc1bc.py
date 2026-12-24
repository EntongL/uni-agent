import torch
import triton
import triton.language as tl


@triton.jit
def _powf_cos_kernel(Xp, Op, n, powv, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    off = base + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    m = off < n
    xv = tl.load(Xp + off, mask=m, other=0.0)
    cv = tl.cos(xv)
    r = tl.where(m, tl.pow(cv, powv), 0.0)
    tl.store(Op + off, r, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, power):
        super().__init__()
        self.power = float(power)

    def forward(self, x):
        dev = x.device
        xf = x.reshape(-1)
        n = xf.numel()
        o = torch.empty_like(xf)
        if n == 0:
            return o.reshape(x.shape)
        bs = 256
        g = (n + bs - 1) // bs
        if g <= 1:
            bs = max(1, triton.next_power_of_2(n))
            g = 1
        elif g <= 512:
            g = 512
        _powf_cos_kernel[(g,)](xf, o, n, self.power, BLOCK_SIZE=bs)
        return o.reshape(x.shape)
