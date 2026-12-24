import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_where_equal_fused(
    p_cond, p_i1, p_i2, p_outX, p_outb, NE, NEB, BLK: tl.constexpr,
):
    neq_acc = 0
    for _kt in tl.range(0, NEB):
        _off_l = _kt * BLK + tl.arange(0, BLK)
        _mv_full_l = _off_l < NE
        _c_l = tl.load(p_cond + _off_l, mask=_mv_full_l, other=0.0)
        _va_l = tl.load(p_i1 + _off_l, mask=_mv_full_l, other=0.0)
        _vb_l = tl.load(p_i2 + _off_l, mask=_mv_full_l, other=0.0)
        _x_l = tl.where(_c_l > 0, _va_l, _vb_l)
        tl.store(p_outX + _off_l, _x_l, mask=_mv_full_l)
        _neq_l = tl.where((_va_l != _vb_l) & _mv_full_l, 1, 0).to(tl.int32)
        neq_acc += tl.sum(_neq_l, 0)
    _b_l = tl.where(neq_acc == 0, 1, 0).to(tl.int8)
    tl.store(p_outb + 0, _b_l)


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
        NEB = (NE + BLK - 1) // BLK
        outX = torch.empty(i1c.shape, device=d, dtype=i1c.dtype)
        outb = torch.empty((1,), device=d, dtype=torch.int8)
        _k_where_equal_fused[(1,)](cc, i1c, i2c, outX, outb, NE, NEB, BLK=BLK, num_warps=4)
        y = bool(outb.item())
        return outX, y


def get_inputs():
    torch.manual_seed(0)
    return [torch.randn((32, 128), dtype=torch.float32),
            torch.randn((32, 128), dtype=torch.float32),
            torch.randn((32, 128), dtype=torch.float32)]


def get_init_inputs():
    return [(32, 128), (32, 128)]
