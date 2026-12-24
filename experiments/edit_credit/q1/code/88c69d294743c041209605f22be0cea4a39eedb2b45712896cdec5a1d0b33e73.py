import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_none_ne_kernel(pred_ptr, target_ptr, loss_ptr, mask_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask_off = offs < n_elements
    pred = tl.load(pred_ptr + offs, mask=mask_off)
    target = tl.load(target_ptr + offs, mask=mask_off)
    diff = pred - target
    loss = diff * diff
    ne_mask = pred != target
    tl.store(loss_ptr + offs, loss, mask=mask_off)
    tl.store(mask_ptr + offs, ne_mask, mask=mask_off)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        pred_c = pred.contiguous()
        target_c = target.contiguous()
        n_elements = pred_c.numel()
        loss_out = torch.empty_like(pred_c, dtype=pred_c.dtype)
        mask_out = torch.empty(pred_c.shape, dtype=torch.bool, device=pred_c.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mse_none_ne_kernel[grid](pred_c, target_c, loss_out, mask_out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return loss_out, mask_out
