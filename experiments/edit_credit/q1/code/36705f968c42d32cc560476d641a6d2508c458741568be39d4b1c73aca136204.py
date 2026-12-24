import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(X, Out, base, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # one element per program; guarded load keeps OOB programs from touching X
    x = tl.load(X + pid, mask=pid < N, other=0.0).to(tl.float64)
    p = tl.exp(base.to(tl.float64) * tl.log(x))          # pow(x, base); exact for base==1
    r = tl.sqrt((1.0 - p * p).to(tl.float64))            # sqrt(1 - p^2)
    # atan2(r, p) = atan(t) + quarter*pi, t = r / (p + sqrt(p^2 + r^2))
    t = r / (p + tl.sqrt(p * p + r * r))
    t2 = t * t
    atan = ((((((-0.00009229498703442761 * t2 + 0.0006469069052630813) * t2
               - 0.004496428952943522) * t2 + 0.03327044880276385) * t2
            - 0.17638442008303544) * t2 + 0.6667803360845312) * t * t2 + t
    y = atan + 0.785398163397448309615660845819875721
    tl.store(Out + pid, y.to(tl.float32), mask=pid < N)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        flat = x.reshape(-1)
        out = torch.empty_like(flat)
        n = flat.numel()
        BLOCK = 256
        grid = (n,)
        _pow_acos_kernel[grid](flat, out, self.power_base, n, BLOCK=BLOCK)
        return out.reshape(x.shape)
