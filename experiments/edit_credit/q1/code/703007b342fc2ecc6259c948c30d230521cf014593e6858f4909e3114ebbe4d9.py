import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (reference):  out = F.hardsigmoid( Mish(x) / 2.0 )
#   Mish(x)          = x * tanh(softplus(x)),   softplus(x) = ln(1 + exp(x))
#   hardsigmoid(y)   = clamp(0.2*y + 0.5, 0, 1)
#
# fp32, exact reference op order:
#   sp   = softplus(x)
#   mish = x * tanh(sp)
#   y    = mish * 0.5
#   out  = clamp(0.2*y + 0.5, 0, 1)
#
# softplus(x) = ln(1+exp(x)) for x<20, else x + ln(1+exp(-x)) (no exp overflow).
# tanh(sp)    = 1 - 2/(exp(2*sp)+1).
#
# Fixed grid of 256 programs; each loops its strided tiles via tl.num_programs(0).
# (avoids a min()-wrapped grid and keeps program count well below coreDim limits.)


@triton.jit
def _mish_hardsigmoid_kernel(x_ptr, y_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    for base in tl.range(0, numel, BLOCK_SIZE * npg):
        cur = base + offs
        mask = cur < numel
        x = tl.load(x_ptr + cur, mask=mask).to(tl.float32)

        e_x = tl.exp(x)
        e_xneg = tl.exp(-x)
        sp_neg = tl.log(e_x + 1.0)            # ln(1+exp(x)), accurate for x < 20
        sp_pos = x + tl.log(e_xneg + 1.0)     # x + ln(1+exp(-x)), avoids overflow
        sp = tl.where(x < 20.0, sp_neg, sp_pos)

        t2 = tl.exp(2.0 * sp) + 1.0
        tanh_sp = 1.0 - 2.0 / t2

        mish = x * tanh_sp
        y = mish * 0.5
        r = 0.2 * y + 0.5
        r = tl.clamp(r, 0.0, 1.0)
        tl.store(y_ptr + cur, r, mask=mask)


def _launch(x: torch.Tensor, y: torch.Tensor, numel: int):
    BLOCK_SIZE = 256
    NUM_PROGS = 256
    grid = (NUM_PROGS,)
    _mish_hardsigmoid_kernel[grid](x, y, numel, BLOCK_SIZE=BLOCK_SIZE)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        y = torch.empty_like(x)
        if numel > 0:
            _launch(x, y, numel)
        return y
