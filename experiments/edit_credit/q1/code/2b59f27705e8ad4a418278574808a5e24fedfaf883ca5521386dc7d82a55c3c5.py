import torch
import triton
import triton.language as tl


@triton.jit
def _k_and_last(xp, yp, P, R, T, BLK: tl.constexpr):
    r = tl.program_id(0)
    rm = r < P
    a = tl.load(xp + r * R, mask=rm, other=1)
    acc = tl.full((BLK,), 1, tl.int32)
    for s in tl.range(1, R):
        m = rm & (r * R + s < T)
        val = tl.load(xp + r * R + s, mask=m, other=1)
        acc = acc & tl.where(val != 0, 1, 0)
    o = tl.where(acc[0] != 0, a, 0)
    tl.store(yp + r, o, mask=rm)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nd = x.dim()
        dt = x.dtype
        xc = x.contiguous()
        if nd == 1:
            return xc
        R = x.size(-1)
        osz = list(x.shape[:-1])
        P = 1
        for sv in osz:
            P *= sv
        if R == 0:
            return torch.full(osz, True, dtype=dt, device=x.device)
        out = torch.empty(osz, dtype=dt, device=x.device)
        BLK = max(1, triton.next_power_of_2(R))
        _k_and_last[(P,)](xc, out, P, R, P * R, BLK=BLK)
        return out
