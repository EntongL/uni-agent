import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqdiff_ne_elementwise(pred_ptr, target_ptr, sqdiff_ptr, mask_ptr,
                           n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    p = tl.load(pred_ptr + offs, mask=m)
    t = tl.load(target_ptr + offs, mask=m)
    d = p - t
    tl.store(sqdiff_ptr + offs, d * d, mask=m)
    tl.store(mask_ptr + offs, (p != t), mask=m)


@triton.jit
def _partial_sum(sqdiff_ptr, part_ptr, n_elements, CH_PER, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    lo = pid * CH_PER
    hi = tl.minimum(lo + CH_PER, n_elements)
    s = 0.0
    base = tl.arange(0, BLOCK_SIZE)
    i = lo
    while i < hi:
        offs = i + base
        mm = offs < hi
        v = tl.load(sqdiff_ptr + offs, mask=mm, other=0.0).to(tl.float32)
        s += tl.sum(v, 0)
        i += BLOCK_SIZE
    tl.store(part_ptr + pid, s)


@triton.jit
def _finalize(part_ptr, n_partial, n_elements_f, out_ptr,
              is_mean: tl.constexpr, BLOCK_P: tl.constexpr):
    offs = tl.arange(0, BLOCK_P)
    m = offs < n_partial
    vals = tl.load(part_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tot = tl.sum(vals, 0)
    if is_mean:
        tot = tot / n_elements_f
    tl.store(out_ptr, tot.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        reduction = self.reduction
        pred_c = pred.contiguous()
        target_c = target.contiguous()
        dev = pred.device
        nelem = pred_c.numel()
        dt = pred_c.dtype

        mask = torch.empty(pred_c.shape, dtype=torch.bool, device=dev)
        BLK = 1024

        if reduction == "none":
            loss = torch.empty(pred_c.shape, dtype=dt, device=dev)
            loss_flat = loss  # contiguous, same flat layout as pred_c
            G = triton.cdiv(nelem, BLK)
            _sqdiff_ne_elementwise[(G,)](pred_c, target_c, loss_flat, mask, nelem,
                                         BLOCK_SIZE=BLK)
            return loss, mask
        else:
            sqdiff = torch.empty(nelem, dtype=dt, device=dev)
            G = triton.cdiv(nelem, BLK)
            _sqdiff_ne_elementwise[(G,)](pred_c, target_c, sqdiff, mask, nelem,
                                         BLOCK_SIZE=BLK)
            NP = 128
            ch_per = triton.cdiv(nelem, NP)
            part = torch.empty(NP, dtype=torch.float32, device=dev)
            _partial_sum[(NP,)](sqdiff, part, nelem, ch_per, BLOCK_SIZE=1024)
            out = torch.empty((), dtype=dt, device=dev)
            is_mean = (reduction == "mean")
            _finalize[(1,)](part, NP, float(nelem), out,
                            is_mean=is_mean, BLOCK_P=256)
            return out, mask
