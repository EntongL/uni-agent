import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_none_sqdiff_ne(pred_ptr, target_ptr, loss_ptr, mask_ptr,
                        n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    p = tl.load(pred_ptr + offs, mask=m)
    t = tl.load(target_ptr + offs, mask=m)
    d = p - t
    tl.store(loss_ptr + offs, d * d, mask=m)
    tl.store(mask_ptr + offs, (p != t), mask=m)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        nelem = pred.numel()
        dt = pred.dtype
        dev = pred.device
        loss = torch.empty(pred.shape, dtype=dt, device=dev)
        mask = torch.empty(pred.shape, dtype=torch.bool, device=dev)
        BLK = 1024
        G = triton.cdiv(nelem, BLK)
        _mse_none_sqdiff_ne[(G,)](pred, target, loss, mask, nelem, BLOCK_SIZE=BLK)
        return loss, mask
