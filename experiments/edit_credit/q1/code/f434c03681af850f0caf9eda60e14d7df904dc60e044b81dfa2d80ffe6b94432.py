import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kern(Xp, Ip, Dp, Op, cp,
          NT, NI, ND,
          SP: tl.constexpr, BT: tl.constexpr, BI: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    # Each program scans a segment of X for isin membership
    seg0 = pid * SP
    # Load isin lookup values
    ii = tl.arange(0, BI)
    im = ii < NI
    iv = tl.load(Ip + ii, mask=im, other=0.)
    # Scan up to 4 tiles of BT in this segment
    acc = tl.zeros((1,), dtype=tl.float32)
    for t in range(4):
        base = seg0 + t * BT
        xo = base + tl.arange(0, BT)
        xm = xo < NT
        xv = tl.load(Xp + xo, mask=xm, other=7.)
        # Check membership: xv == any isin value
        hits = tl.zeros((BT,), dtype=tl.float32)
        for k in range(BI):
            val_k = tl.sum(tl.where(ii == k, iv, 0.), 0)
            ek = tl.where((k < NI) & xm, (xv == val_k).to(tl.float32), 0.)
            hits = hits + ek
        acc += tl.sum(hits, 0)
    tl.store(cp + pid, tl.sum(acc, 0))
    # deg2rad: all programs compute, only pid==0 stores
    di = tl.arange(0, BD)
    dm = di < ND
    dv = tl.load(Dp + di, mask=dm, other=0.)
    rv = dv * 0.017453292519943295
    sm = dm & (pid == 0)
    tl.store(Op + di, rv, mask=sm)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))
        self._NI = len(isin_values)
        self._ND = len(degree_values)

    def forward(self, x):
        x = x.contiguous()
        NT = x.numel()
        NI = self._NI
        ND = self._ND
        dev = x.device

        NP = 256
        BT = 1024
        SP = 4 * BT
        BI = triton.next_power_of_2(NI)
        BD = triton.next_power_of_2(ND)

        out = torch.empty(ND, device=dev, dtype=torch.float32)
        cnt = torch.empty(NP, device=dev, dtype=torch.float32)

        _kern[(NP,)](x, self.isin_values, self.degree_values, out, cnt,
                     NT, NI, ND, SP, BT, BI, BD)
        return out
