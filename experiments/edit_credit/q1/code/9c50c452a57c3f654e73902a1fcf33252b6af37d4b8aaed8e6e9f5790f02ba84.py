import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_dim1_kernel(X, Out,
                              B, C, HW,
                              BLOCK_C: tl.constexpr,
                              BLOCK_HW: tl.constexpr):
    # X: (B, C, HW) contiguous.
    # op1 = mean(X, dim=1, keepdim=True)  -> (B, C, HW) where each c row == mean over c
    # op2 = softmax(op1, dim=1)           -> (B, C, HW)
    b = tl.program_id(0)
    hwb = tl.program_id(1)
    base = b * C * HW
    ci = tl.arange(0, BLOCK_C)
    hi = hwb * BLOCK_HW + tl.arange(0, BLOCK_HW)
    cmask = ci < C
    hmask = hi < HW
    mask2 = cmask[:, None] & hmask[None, :]
    ptrs = X + base + ci[:, None] * HW + hi[None, :]
    vals = tl.load(ptrs, mask=mask2, other=0.0)
    # mean over dim1 (C axis)
    csum = tl.sum(vals, 0)                       # (BLOCK_HW,)
    ccount = tl.sum(tl.where(cmask, 1, 0), 0)    # scalar = C
    meanrow = csum / ccount                      # (BLOCK_HW,)
    # broadcast mean back to (BLOCK_C, BLOCK_HW) (keepdim semantics)
    mrow = tl.broadcast_to(meanrow[None, :], (BLOCK_C, BLOCK_HW))
    # softmax over dim1 (C axis) of mrow
    mx = tl.max(mrow, 0)
    e = tl.exp(mrow - mx[None, :])
    s = tl.sum(e, 0)
    r = e / s[None, :]
    optrs = Out + base + ci[:, None] * HW + hi[None, :]
    tl.store(optrs, r.to(Out.dtype.element_ty), mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        orig_shape = x.shape
        B, C = x.shape[0], x.shape[1]
        HW = 1
        for d in x.shape[2:]:
            HW *= d
        x3 = x.reshape(B, C, HW).contiguous()
        obuf = torch.empty_like(x3)
        BLOCK_HW = 32
        BLOCK_C = max(triton.next_power_of_2(C), 1)
        grid = (B, triton.cdiv(HW, BLOCK_HW))
        _mean_softmax_dim1_kernel[grid](x3, obuf, B, C, HW,
                                        BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return obuf.reshape(orig_shape)
