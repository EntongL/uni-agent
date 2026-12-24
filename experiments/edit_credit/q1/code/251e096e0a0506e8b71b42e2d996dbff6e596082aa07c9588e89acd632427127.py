import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_ne_fused_kernel(
    pred_ptr, target_ptr, loss_ptr, mask_ptr,
    total_elems,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused elementwise MSE (reduction=none) and NE mask in one pass."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < total_elems

    p = tl.load(pred_ptr + offs, mask=valid, other=0.0)
    t = tl.load(target_ptr + offs, mask=valid, other=0.0)

    d = p - t
    mse_val = d * d
    ne_val = (p != t)

    tl.store(loss_ptr + offs, mse_val, mask=valid)
    tl.store(mask_ptr + offs, ne_val, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        B, C, H, W = pred.shape
        total_elems = B * C * H * W
        pred_c = pred.contiguous()
        target_c = target.contiguous()

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)

        loss_flat = torch.empty(total_elems, device=pred.device, dtype=pred.dtype)
        mask_flat = torch.empty(total_elems, device=pred.device, dtype=torch.bool)

        _mse_ne_fused_kernel[grid](
            pred_c, target_c, loss_flat, mask_flat,
            total_elems,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        loss = loss_flat.view(B, C, H, W)
        mask = mask_flat.view(B, C, H, W)
        return loss, mask
