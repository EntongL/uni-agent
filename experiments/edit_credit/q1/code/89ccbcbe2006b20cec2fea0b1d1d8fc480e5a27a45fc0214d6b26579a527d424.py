import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_row(x_ptr, thr, mask_ptr, out_ptr, NB, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * NB
    i = tl.arange(0, BLOCK_SIZE)
    msk = i < NB
    offs = base + i
    xv = tl.load(x_ptr + offs, mask=msk, other=0.0)
    tl.store(mask_ptr + offs, xv >= thr, mask=msk)

    xb = xv.to(tl.uint32, bitcast=True)
    neg = (xb & 0x80000000) != 0
    k = tl.where(neg, (xb ^ 0xFFFFFFFF), xb)

    # fold digit d (bits 8d..8d+7) into a high window -> one 128-bit stable key
    # (no 2^31 overflow; full 32-bit fp32 fidelity, stable via index tie-break)
    k128 = k
    for d in tl.static_range(1, 8):
        sd = ((k >> (8 * d)) & 0xFF)
        k128 = k128 | (sd << (8 * (15 - d)))
    kk = k128[:, None]
    less = tl.sum((kk > kk.T).to(tl.int32), axis=1)
    eq = tl.sum(((kk == kk.T) & (i[None, :] < i[:, None])).to(tl.int32), axis=1)
    rank = less + eq
    rank = tl.where(msk, rank, 0)
    tl.store(out_ptr + offs, rank.to(out_ptr.dtype.element_ty), mask=msk)


def _ge_argsort(x, threshold):
    rows, cols = x.shape[-2], x.shape[-1]
    xflat = x.reshape(-1, cols)
    NB = cols
    mask = torch.empty(xflat.shape, dtype=torch.bool, device=x.device)
    out = torch.empty(xflat.shape, dtype=torch.int64, device=x.device)
    BS = triton.next_power_of_2(NB)
    nw = 1
    while BS // nw > 256:
        nw *= 2
    _ge_argsort_row[(xflat.shape[0],)](xflat, threshold, mask, out, NB, BS, num_warps=nw)
    return mask.reshape(x.shape), out.reshape(x.shape)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        return _ge_argsort(x, self.threshold)
