import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(Xp, Wp, Op, HW, N, C, BLOCK: tl.constexpr):
    LN2: tl.constexpr = 0.69314718055994530942
    pid = tl.program_id(0)
    for n in tl.range(pid, N, tl.num_programs(0)):
        for c in tl.range(0, C):
            base = n * C * HW + c * HW
            w = tl.load(Wp + c)
            for hw0 in tl.range(0, HW, BLOCK):
                offs = hw0 + tl.arange(0, BLOCK)
                x = tl.load(Xp + base + offs)
                ax = tl.abs(x)
                pos = x >= 0.0
                m = tl.where(pos, ax, 0.0) * 2.0
                e = tl.exp(-m)
                num = 1.0 - e
                den = 1.0 + e
                tpos = num / den
                tneg = -tpos
                t = tl.where(pos, tpos, tneg)
                y = tl.where(t >= 0.0, t, w * t)
                tl.store(Op + base + offs, y)


def _launch(X, W, C, H, Wd, BLOCK=128):
    B = X.shape[0]
    HW = H * Wd
    out = torch.empty_like(X)
    _tanh_prelu_kernel[(B,)](X, W, out, HW, B, C, BLOCK=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        C = x.shape[1]
        H = x.shape[2]
        Wd = x.shape[3]
        return _launch(x, self.prelu.weight, C, H, Wd)
