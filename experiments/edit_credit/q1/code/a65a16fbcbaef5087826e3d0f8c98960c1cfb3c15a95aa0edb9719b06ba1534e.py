import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(
    y_pred_ptr,
    y_true_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < numel
    pred = tl.load(y_pred_ptr + offs, mask=mask, other=0.0)
    target = tl.load(y_true_ptr + offs, mask=mask, other=0.0)
    diff = pred - target
    sum_sq = tl.sum(diff * diff)
    mse = sum_sq / numel
    result = tl.log(mse + 1e-8)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        out = torch.empty(1, device=y_pred.device, dtype=y_pred.dtype)
        numel = y_pred.numel()
        BLOCK = 1024
        _mse_log_kernel[(1,)](
            y_pred,
            y_true,
            out,
            numel,
            BLOCK=BLOCK,
        )
        return out
