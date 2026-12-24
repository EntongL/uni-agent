import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kern_squeeze_then_topk_lastdim(
    pX_in, pY_out,
    iN_ch, iH_sp, iW_last,
    iTotalRows_lead,
    cK_depth: tl.constexpr,
    bSqueezeCollapsesC: tl.constexpr,
    cBLOCK_W: tl.constexpr,
    cBLOCK_R: tl.constexpr,
):
    iProg0 = tl.program_id(0)
    iRowBase = iProg0 * cBLOCK_R

    rIdx = tl.arange(0, cBLOCK_R)
    wIdx = tl.arange(0, cBLOCK_W)
    iAbsRows = iRowBase + rIdx

    bRowLive = iAbsRows < iTotalRows_lead

    # Decompose absolute row into (n, c, h) for input addressing
    iH = iAbsRows % iH_sp
    iTmp = iAbsRows // iH_sp
    if bSqueezeCollapsesC:
        iC = tl.zeros_like(iH)
        iN = iTmp
    else:
        iC = iTmp % iN_ch
        iN = iTmp // iN_ch

    # Input linear row offset (into 4D tensor flattened as N*C*H*W)
    iInRowOff = (iN * iN_ch + iC) * iH_sp + iH

    # 2D load mask
    bColLive = wIdx[None, :] < iW_last
    bLoadMask = bRowLive[:, None] & bColLive

    # Gather input tile [cBLOCK_R, cBLOCK_W]
    pSrc = pX_in + iInRowOff[:, None] * iW_last + wIdx[None, :]
    tData = tl.load(pSrc, mask=bLoadMask, other=float('-inf'))

    # Output row offset
    if bSqueezeCollapsesC:
        iOutRowOff = iN * iH_sp + iH
    else:
        iOutRowOff = iAbsRows

    # Top-K via successive extraction
    tWork = tData

    for iKstep in tl.static_range(cK_depth):
        fMaxVal = tl.max(tWork, axis=1)
        pDstCol = pY_out + iOutRowOff * cK_depth + iKstep
        tl.store(pDstCol, fMaxVal, mask=bRowLive)
        bAtMax = (tWork == fMaxVal[:, None]) & bLoadMask
        tWork = tl.where(bAtMax, float('-inf'), tWork)


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x):
        N, C, H, W = x.shape
        K = self.k
        squeeze_c = (self.dim == 1) and (C == 1)

        if squeeze_c:
            out_shape = (N, H, K)
            total_rows = N * H
        else:
            out_shape = (N, C, H, K)
            total_rows = N * C * H

        y = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BW = triton.next_power_of_2(W)
        BR = 8
        nprogs = (total_rows + BR - 1) // BR

        _kern_squeeze_then_topk_lastdim[(nprogs,)](
            x, y,
            C, H, W,
            total_rows,
            K,
            squeeze_c,
            BW,
            BR,
        )
        return y
