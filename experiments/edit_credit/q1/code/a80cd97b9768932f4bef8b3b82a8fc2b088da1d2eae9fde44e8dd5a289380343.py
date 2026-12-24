import torch
import triton
import triton.language as tl


@triton.jit
def _log_permute_kernel(X, Y, C, R, OUTC, OUTR, TOTAL, BLK: tl.constexpr):
    off = tl.arange(0, BLK)
    t = off
    m = t < TOTAL
    # output index t in row-major (outC, outR) -> (outI, outJ)
    outI = t // OUTR
    outJ = t % OUTR
    # source index (inI, inJ) = (outI, outJ) transposed -> flat (row-major inC, inR)
    inI = outJ
    inJ = outI
    flat = inI * C + inJ
    v = tl.load(X + flat, mask=m)
    tl.store(Y + t, tl.log(v), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def _plan(self, expr):
        # out index k <- src index p[k] (RHS char -> LHS char position)
        LHS, RHS = expr.split("->")
        LHS = LHS.replace(" ", "")
        RHS = RHS.replace(" ", "")
        p = [LHS.index(ch) for ch in RHS]
        perm = [0] * len(RHS)
        for k in range(len(RHS)):
            perm[p[k]] = k
        return len(RHS), tuple(perm)

    def forward(self, x):
        rank, perm = self._plan(self.einsum_expr)
        inC = int(x.shape[1])
        inR = int(x.shape[0])
        outC, outR = inR, inC
        if rank == 2 and perm == (1, 0):
            outC, outR = inC, inR
        out = torch.empty((outC, outR), dtype=x.dtype, device=x.device)
        total = outC * outR
        BLK = 1024
        grid = ((total + BLK - 1) // BLK,)
        _log_permute_kernel[grid](x, out, inC, inR, outC, outR, total, BLK=BLK)
        return out
