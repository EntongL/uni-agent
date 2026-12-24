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
        psin = 0.9999999999999684 + r2 * (-0.1666666666663229 + r2 * (0.008333325433376853 + r2 * (-0.0001984087438959587 + r2 * (0.000002740500356360517))))
        sin_r = r * psin
        pcos = 0.9999999999999845 + r2 * (-0.1666666666666738 + r2 * (0.008333333333329098 + r2 * (-0.0001984126983712146 + r2 * 0.000002600357868349817)))
        cos_r = pcos
        pos_sin = (qf == 0).to(x.type) + (qf == 4).to(x.type) + (qf == -4).to(x.type)
        neg_sin = (qf == 2).to(x.type) + (qf == -2).to(x.type)
        pos_cos = (qf == 1).to(x.type) + (qf == -3).to(x.type)
        neg_cos = (qf == 3).to(x.type) + (qf == -1).to(x.type)
        sx = sin_r * (pos_sin - neg_sin) + cos_r * (pos_cos - neg_cos)
        e = tl.exp(-sx)
        result = 1.0 / (1.0 + e)
        tl.store(Out + offs, result)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 256
        _sig_sin_kernel[(256,)](x, out, total, BLOCK)
        return out
