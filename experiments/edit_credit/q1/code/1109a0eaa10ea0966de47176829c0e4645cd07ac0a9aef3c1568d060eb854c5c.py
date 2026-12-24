import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k0_where_eqcount(
    p_cond, p_in1, p_in2, p_outX, p_neq_ct, NE, BLK: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * BLK
    ov = base + tl.arange(0, BLK)
    mfull = ov < NE
    c = tl.load(p_cond + ov, mask=mfull, other=0.0)
    va = tl.load(p_in1 + ov, mask=mfull, other=0.0)
    vb = tl.load(p_in2 + ov, mask=mfull, other=0.0)
    x = tl.where(c > 0, va, vb)
    tl.store(p_outX + ov, x, mask=mfull)
    neq = tl.where((va != vb) & mfull, 1, 0).to(tl.int32)
    tl.atomic_add(p_neq_ct + 0, tl.sum(neq, 0))


@triton.jit
def _k1_boolize(p_neq_ct, p_outb):
    ct = tl.load(p_neq_ct + 0)
    b = tl.where(ct == 0, 1, 0).to(tl.int8)
    tl.store(p_outb + 0, b)


class ModelNew(nn.Module):
    def __init__(self, condition_shape, input_shape):
        super().__init__()

    def forward(self, condition, input1, input2):
        i1c = input1.contiguous()
        i2c = input2.contiguous()
        cc = condition.contiguous()
        NE = int(i1c.numel())
        d = i1c.device
        BLK = 1024
        NWP = (NE + BLK - 1) // BLK
        outX = torch.empty(i1c.shape, device=d, dtype=i1c.dtype)
        neq_ct = torch.zeros((1,), device=d, dtype=torch.int32)
        outb = torch.empty((1,), device=d, dtype=torch.int8)
        _k0_where_eqcount[(NWP,)](cc, i1c, i2c, outX, neq_ct, NE, BLK=BLK, num_warps=4)
        _k1_boolize[(1,)](neq_ct, outb, num_warps=1)
        y = bool(outb.item())
        return outX, y


def get_inputs():
    torch.manual_seed(0)
    return [torch.randn((32, 128), dtype=torch.float32),
            torch.randn((32, 128), dtype=torch.float32),
            torch.randn((32, 128), dtype=torch.float32)]


def get_init_inputs():
    return [(32, 128), (32, 128)]
