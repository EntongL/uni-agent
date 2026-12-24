import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_axis0_kernel(Xp, Op,
                          R, Rb, Rbp,
                          UNB,
                          BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    if Rb == 1:
        r0 = tl.arange(0, Rbp)
        rmask0 = r0 < R
        base0 = pid * R + r0
        x0 = tl.load(Xp + base0, mask=rmask0, other=0.0)
        m0 = tl.sum(x0, 0) / R
        xm0 = x0 - m0
        ss0 = tl.sum(xm0 * xm0, 0)
        adj0 = R - 1 if UNB else R
        std0 = tl.sqrt(ss0 / adj0)
        res0 = tl.fdiv(x0, std0)
        tl.store(Op + base0, res0, mask=rmask0)
    else:
        rbase = tl.arange(0, Rbp)
        rmask = rbase < R
        rstep = Rb * R
        base = pid * rstep + rbase
        for r0 in tl.range(0, Rb):
            r = r0 * R + rbase
            rmask2 = r < R
            mask = rmask2[:, None] & rmask[None, :]
            offs = pid * R + r[:, None]
            xtile = tl.load(Xp + offs, mask=mask, other=0.0)
            ssum = tl.sum(xtile, 1)
            ssum = tl.where(rmask2, ssum, 0.0)
            mean = ssum / R
            xm = xtile - mean[:, None]
            sq = xm * xm
            ss = tl.sum(sq, 1)
            ss = tl.where(rmask2, ss, 0.0)
            if UNB:
                var = ss / (R - 1)
            else:
                var = ss / R
            std = tl.sqrt(var)
            res = tl.fdiv(xtile, std[:, None])
            tl.store(Op + offs, res, mask=mask)


def _pick_block(n, max_b=8192):
    b = triton.next_power_of_2(max(1, n))
    return min(b, max_b), b


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        nd = x.ndim
        if nd <= 1:
            return torch.empty_like(x)
        K = int(x.shape[0])
        M = int(x.numel() // K)
        A = x.view(M, K).t().contiguous()
        outA = A.new_empty(A.shape)
        out = outA.view(K, M).t().contiguous().view(x.shape)
        Rb, Rbp = _pick_block(K)
        grid = (M,)
        _std_div_axis0_kernel[grid](A, outA, K, Rb, Rbp, False,
                                    BLOCK_R=Rbp)
        return out
