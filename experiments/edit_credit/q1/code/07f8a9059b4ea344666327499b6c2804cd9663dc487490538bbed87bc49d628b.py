import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad2d_flip_kernel(Xp, Op,
                       N, C, H, W,
                       PN, PC, PH, PW,
                       pval,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = PN * PC * PH * PW
    mask = offs < total

    # linear -> (pn, pc, ph, pw) row-major, pw fastest
    pw = offs % PW
    tmp = offs // PW
    ph = tmp % PH
    tmp = tmp // PH
    pc = tmp % PC
    pn = tmp // PC

    # out[n,c,r,s] = x[N-1-n, C-1-c, H-1-r, W-1-s]
    # where (n,c,r,s) = (pn,pc,ph,pw); inside region iff 2<=pn<=N+1, 2<=pc<=C+1,
    # 2<=ph<=H+1, 2<=pw<=W+1  (PH=H+4, PW=W+4)
    valid_n = (pn >= 2) & (pn <= N + 1)
    valid_c = (pc >= 2) & (pc <= C + 1)
    valid_r = (ph >= 2) & (ph <= H + 1)
    valid_s = (pw >= 2) & (pw <= W + 1)
    inside = valid_n & valid_c & valid_r & valid_s

    xn = N - 1 - pn
    xc = C - 1 - pc
    xr = H - 1 - ph
    xs = W - 1 - pw
    xidx = (((xn * C + xc) * H + xr) * W + xs)

    val = tl.load(Xp + xidx, mask=inside & mask, other=0.0)
    val = tl.where(inside, val, pval)
    tl.store(Op + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        PN, PC, PH, PW = N + 4, C + 4, H + 4, W + 4
        out = torch.empty((PN, PC, PH, PW), dtype=x.dtype, device=x.device)
        x = x.contiguous()
        BLOCK_SIZE = 1024
        total = PN * PC * PH * PW
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad2d_flip_kernel[grid](
            x, out,
            N, C, H, W,
            PN, PC, PH, PW,
            self.pv,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
