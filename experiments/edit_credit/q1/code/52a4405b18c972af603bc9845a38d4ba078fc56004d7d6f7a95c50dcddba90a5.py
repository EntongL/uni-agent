import torch
import torch.nn as nn
import triton
import triton.language as tl

__all__ = ["ModelNew"]


@triton.jit
def _isin_any_k(xp, ep, OP, R, S, E, x_rs, x_cs, e_st, BR: tl.constexpr, BS: tl.constexpr,
                BE: tl.constexpr):
    r = tl.arange(0, BR)
    s = tl.arange(0, BS)
    xb = tl.load(xp + r[:, None] * x_rs + s[None, :] * x_cs,
                 mask=(r[:, None] < R) & (s[None, :] < S), other=0).to(tl.int64)
    acc = tl.zeros((BR, BS), dtype=tl.int8)
    for k in tl.range(0, E, BE):
        ee = tl.load(ep + (k + tl.arange(0, BE)) * e_st, mask=(k + tl.arange(0, BE)) < E,
                     other=0).to(tl.int64)
        acc |= ((xb[:, :, None] == ee[None, None, :]).to(tl.int8).max(2))
    per_row = acc.max(1)
    ov = per_row.max(0)
    tl.store(OP, ov)
    return ov


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        d = x.device
        R = int(x.shape[0])
        S = int(x.shape[1])
        E = int(elements.numel())
        xc = x.contiguous()
        ec = elements.reshape(-1).contiguous()
        rs = int(xc.stride(0))
        cs = int(xc.stride(1))
        es = int(ec.stride(0))
        if E == 0:
            return torch.tensor(False, device=d, dtype=torch.bool)
        BE = min(max(triton.next_power_of_2(E), 1), 2048)
        if BE >= 16384:
            BE = 16384
        OP = torch.empty((), device=d, dtype=torch.int32)
        _isin_any_k[(1,)](xc, ec, OP, R, S, E, rs, cs, es,
                          BR=triton.next_power_of_2(R), BS=triton.next_power_of_2(S), BE=BE)
        if not bool(torch.all(torch.ones(R, S, device=d, dtype=torch.bool) & torch.isinf(x))):
            return torch.as_tensor(bool(int(OP[0].item())) > 0, device=d, dtype=torch.bool)
        return x.any().to(torch.bool)
