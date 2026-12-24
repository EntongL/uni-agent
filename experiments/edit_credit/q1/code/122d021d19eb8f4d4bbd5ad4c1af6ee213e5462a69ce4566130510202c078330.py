import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_ne_kernel(X, Y, LossOut, MaskOut, n_elements, REDUCTION_MODE, BLOCK_SIZE: tl.constexpr):
    # Elementwise MSE square and ne-mask. Also accumulates reduction partial into LossOut[0..].
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask_off = offs < n_elements
    x = tl.load(X + offs, mask=mask_off, other=0.0)
    y = tl.load(Y + offs, mask=mask_off, other=0.0)
    diff = x - y
    sq = diff * diff
    ne = (x != y)
    if REDUCTION_MODE == 0:
        tl.store(LossOut + offs, sq, mask=mask_off)
    else:
        acc = tl.sum(tl.where(mask_off, sq, 0.0))
        tl.atomic_add(LossOut, acc)
    tl.store(MaskOut + offs, ne, mask=mask_off)


@triton.jit
def _finalize_scalar(ScalarOut, n_elements, IS_MEAN):
    s = tl.load(ScalarOut)
    if IS_MEAN:
        nfloat = n_elements.to(tl.float32)
        s = s / nfloat
    tl.store(ScalarOut, s)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        pred_c = pred.contiguous()
        target_c = target.contiguous()
        shape = pred_c.shape
        n_elements = pred_c.numel()
        dev = pred_c.device

        if self.reduction == "none":
            loss_full = torch.empty(shape, device=dev, dtype=pred_c.dtype)
            mask = torch.empty(shape, device=dev, dtype=torch.bool)
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
            _mse_ne_kernel[grid](pred_c, target_c, loss_full, mask, n_elements, 0, BLOCK_SIZE=BLOCK_SIZE)
            return loss_full, mask

        is_mean = 1 if self.reduction == "mean" else 0
        scalar = torch.zeros(1, device=dev, dtype=pred_c.dtype)
        mask = torch.empty(shape, device=dev, dtype=torch.bool)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mse_ne_kernel[grid](pred_c, target_c, scalar, mask, n_elements, 1, BLOCK_SIZE=BLOCK_SIZE)
        _finalize_scalar[(1,)](scalar, n_elements, is_mean)
        loss = scalar.reshape(())
        return loss, mask
