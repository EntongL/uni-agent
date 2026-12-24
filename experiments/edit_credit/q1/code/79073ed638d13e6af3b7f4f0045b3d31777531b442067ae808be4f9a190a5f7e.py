import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_loss_none_kernel(y_pred, y_true, out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    pred = tl.load(y_pred + offs, mask=mask, other=0.0)
    true = tl.load(y_true + offs, mask=mask, other=0.0)
    diff = pred - true
    tl.store(out + offs, diff * diff * 2.0, mask=mask)


@triton.jit
def _mse_loss_reduce_kernel(y_pred, y_true, out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    pred = tl.load(y_pred + offs, mask=mask, other=0.0)
    true = tl.load(y_true + offs, mask=mask, other=0.0)
    diff = pred - true
    sq = tl.sum(diff * diff)
    tl.store(out, sq)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        numel = y_pred.numel()
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        if self.reduction == "none":
            out = torch.empty_like(y_pred)
            _mse_loss_none_kernel[grid](y_pred, y_true, out, numel, BLOCK=BLOCK)
            return out
        sq_sum = torch.empty(1, device=y_pred.device, dtype=torch.float32)
        _mse_loss_reduce_kernel[grid](y_pred, y_true, sq_sum, numel, BLOCK=BLOCK)
        if self.reduction == "mean":
            loss = sq_sum / numel
        else:
            loss = sq_sum
        return loss * 2.0
