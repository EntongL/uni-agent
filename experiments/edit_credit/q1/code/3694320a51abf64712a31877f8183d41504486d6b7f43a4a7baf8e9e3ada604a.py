import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_addcmul_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    nf,          # num_features (runtime)
    p,           # norm order (float scalar)
    rcp,         # 1.0 / p
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < nf
    base = row * nf

    x_row = tl.load(x_ptr + base + offs, mask=mask, other=0.0)

    # p-norm over the feature (last) dimension, matching F.normalize(x, p=p, dim=-1)
    absx = tl.abs(x_row)
    xp = tl.math.pow(absx, p)
    s = tl.sum(xp, 0)
    norm = tl.math.pow(s, rcp)
    norm = tl.where(norm == 0.0, 1.0, norm)

    xn = x_row / norm

    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)

    # torch.addcmul(bias, x, weight) == bias + x * weight
    res = b + xn * w

    tl.store(out_ptr + base + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = float(p)

    def forward(self, x, weight, bias):
        x = x.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()

        batch_size = x.shape[0]
        nf = x.shape[1]

        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(nf)
        p = self.p
        rcp = 1.0 / p

        _norm_addcmul_kernel[(batch_size,)](
            x, weight, bias, out,
            nf, p, rcp,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
