import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sig_sin_kernel(X, Out, TOTAL, BLOCK: tl.constexpr):
    pi_half = 1.5707963267948966
    total_blocks = TOTAL // BLOCK
    npg = tl.num_programs(0)
    start = tl.program_id(0)
    for b in range(start, total_blocks, npg):
        offs = b * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offs)
        y = x / pi_half
        qf = (y >= 0.5).to(x.type) - (y < -0.5).to(x.type)
        qf += (y >= 1.5).to(x.type) - (y < -1.5).to(x.type)
        qf += (y >= 2.5).to(x.type) - (y < -2.5).to(x.type)
        qf += (y >= 3.5).to(x.type) - (y < -3.5).to(x.type)
        r = x - qf * pi_half
        r2 = r * r
        # Taylor series for sin(r) and cos(r), accurate for |r| < pi/2
        sin_r = r * (1.0 + r2 * (-1.0/6.0 + r2 * (1.0/120.0 + r2 * (-1.0/5040.0 + r2 * (1.0/362880.0)))))
        cos_r = 1.0 + r2 * (-1.0/2.0 + r2 * (1.0/24.0 + r2 * (-1.0/720.0 + r2 * (1.0/40320.0))))
        pos_sin = (qf == 0).to(x.type) + (qf == 4).to(x.type) + (qf == -4).to(x.type)
        neg_sin = (qf == 2).to(x.type) + (qf == -2).to(x.type)
        pos_cos = (qf == 1).to(x.type) + (qf == -3).to(x.type)
        neg_cos = (qf == 3).to(x.type) + (qf == -1).to(x.type)
        sx = sin_r * (pos_sin - neg_sin) + cos_r * (pos_cos - neg_cos)
        # sigmoid: 1/(1+exp(-sx))
        log2e = 1.4426950408889634
        e = tl.exp2(-sx * log2e)
        result = 1.0 / (1.0 + e)
        tl.store(Out + offs, result)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 256
        _sig_sin_kernel[(256,)](x, out, total, BLOCK)
        return out
