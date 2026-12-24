import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_ne_elementwise_kernel(
    pred_ptr, target_ptr, loss_ptr, mask_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Elementwise: loss[i] = (pred[i]-target[i])^2, mask[i] = pred[i] != target[i]."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask_valid = offs < n_elements

    pred = tl.load(pred_ptr + offs, mask=mask_valid)
    target = tl.load(target_ptr + offs, mask=mask_valid)

    diff = pred - target
    loss_val = diff * diff
    ne_val = (pred != target)

    tl.store(loss_ptr + offs, loss_val, mask=mask_valid)
    tl.store(mask_ptr + offs, ne_val, mask=mask_valid)


@triton.jit
def _mse_ne_reduce_kernel(
    pred_ptr, target_ptr, loss_ptr, mask_ptr,
    n_elements,
    REDUCTION_MODE: tl.constexpr,  # 0=mean, 1=sum
    BLOCK_SIZE: tl.constexpr,
):
    """Reduced MSE: accumulate sum of (pred-target)^2, and elementwise ne mask."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask_valid = offs < n_elements

    pred = tl.load(pred_ptr + offs, mask=mask_valid, other=0.0)
    target = tl.load(target_ptr + offs, mask=mask_valid, other=0.0)

    diff = pred - target
    sq = diff * diff
    # zero out invalid
    sq = tl.where(mask_valid, sq, 0.0)
    block_sum = tl.sum(sq, axis=0)

    # atomic add to scalar loss
    tl.atomic_add(loss_ptr, block_sum)

    ne_val = (pred != target)
    tl.store(mask_ptr + offs, ne_val, mask=mask_valid)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        orig_shape = pred.shape
        n_elements = pred.numel()
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)

        BLOCK_SIZE = 1024

        if self.reduction == "none":
            loss_out = torch.empty_like(pred_flat, device=pred.device, dtype=pred.dtype)
            mask_out = torch.empty(n_elements, device=pred.device, dtype=torch.bool)
            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
            _mse_ne_elementwise_kernel[grid](
                pred_flat, target_flat, loss_out, mask_out,
                n_elements,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            loss = loss_out.view(orig_shape)
        else:
            # mean or sum: need scalar reduction
            loss_scalar = torch.zeros(1, device=pred.device, dtype=pred.dtype)
            mask_out = torch.empty(n_elements, device=pred.device, dtype=torch.bool)
            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
            reduction_mode = 0 if self.reduction == "mean" else 1
            _mse_ne_reduce_kernel[grid](
                pred_flat, target_flat, loss_scalar, mask_out,
                n_elements,
                REDUCTION_MODE=reduction_mode,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            if self.reduction == "mean":
                loss_scalar = loss_scalar / n_elements
            loss = loss_scalar.squeeze()

        mask = mask_out.view(orig_shape)
        return loss, mask
