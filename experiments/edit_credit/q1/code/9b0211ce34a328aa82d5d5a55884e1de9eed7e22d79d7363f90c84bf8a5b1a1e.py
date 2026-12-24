import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_ne_kernel(X, Y, LossOut, MaskOut, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask_off = offs < n_elements
    x = tl.load(X + offs, mask=mask_off)
    y = tl.load(Y + offs, mask=mask_off)
    diff = x - y
    loss = diff * diff
    ne = (x != y)
    tl.store(LossOut + offs, loss, mask=mask_off)
    tl.store(MaskOut + offs, ne, mask=mask_off)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        pred_c = pred.contiguous()
        target_c = target.contiguous()
        n_elements = pred_c.numel()

        loss_full = torch.empty(pred_c.shape, device=pred_c.device, dtype=pred_c.dtype)
        mask = torch.empty(pred_c.shape, device=pred_c.device, dtype=torch.bool)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mse_ne_kernel[grid](pred_c, target_c, loss_full, mask, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        if self.reduction == "none":
            loss = loss_full
        elif self.reduction == "mean":
            loss = loss_full.mean()
        elif self.reduction == "sum":
            loss = loss_full.sum()
        else:
            loss = loss_full.mean()

        return loss, mask
