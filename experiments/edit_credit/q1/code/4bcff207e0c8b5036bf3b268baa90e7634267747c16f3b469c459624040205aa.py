import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_loss_kernel(y_pred, y_true, out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    pred = tl.load(y_pred + offs, mask=mask, other=0.0)
    true = tl.load(y_true + offs, mask=mask, other=0.0)
    diff = pred - true
    sq = tl.sum(diff * diff)
    tl.store(out, sq)


@triton.jit
def _scale_kernel(src, out, scale):
    tl.store(out, tl.load(src) * scale)


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        numel = y_pred.numel()
        sq_sum = torch.empty(1, device=y_pred.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _mse_loss_kernel[grid](y_pred, y_true, sq_sum, numel, BLOCK=BLOCK)
        if self.reduction == "mean":
            loss = sq_sum / numel
        elif self.reduction == "sum":
            loss = sq_sum
        else:
            loss = sq_sum
        out = torch.empty((), device=y_pred.device, dtype=torch.float32)
        _scale_kernel[(1,)](loss, out, 2.0)
        return out
