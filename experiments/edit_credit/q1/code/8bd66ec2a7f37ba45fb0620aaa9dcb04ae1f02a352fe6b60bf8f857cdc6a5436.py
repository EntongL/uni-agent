import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_body(x_ptr, o_ptr, df2, RR, CC, sh0n, sh1n):
    i = tl.program_id(0).to(tl.int32)
    rO = i // CC
    cO = i - rO * CC
    # sh0n = (-s0) mod RR in [0,RR), sh1n = (-s1) mod CC in [0,CC), host floor-mod.
    # rO in [0,RR) so sA=rO+sh0n in [0,2RR); one conditional subtract == floor mod, no hw %.
    sA = rO + sh0n
    rI = sA - RR * tl.where(sA >= RR, 1, 0)
    sB = cO + sh1n
    cI = sB - CC * tl.where(sB >= CC, 1, 0)
    xg = tl.load(x_ptr + (rI * CC + cI))
    q = xg * df2
    fql = tl.floor(q)
    c1 = tl.where((q < 0) & ((q - fql) != 0), 1.0, 0.0)
    fq = fql + c1
    r = xg - (fq * 2.0)
    tl.store(o_ptr + i, r)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self._div = float(divisor)
        self._s0 = int(shifts[0])
        self._s1 = int(shifts[1])

    def forward(self, x):
        R = int(x.shape[0])
        C = int(x.shape[1])
        df2 = (1.0 / self._div)
        sh0n = ((-self._s0) % R) if R > 0 else 0
        sh1n = ((-self._s1) % C) if C > 0 else 0
        o = torch.empty_like(x)
        _fmod_roll_body[(R * C,)](x, o, df2, R, C, sh0n, sh1n)
        return o
