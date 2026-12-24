import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(
    y_pred_ptr,
    y_true_ptr,
    out_ptr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    pred = tl.load(y_pred_ptr + offs)
    target = tl.load(y_true_ptr + offs)
    diff = pred - target
    sum_sq = tl.sum(diff * diff)
    tl.atomic_add(out_ptr, sum_sq)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(1, device=y_pred.device, dtype=y_pred.dtype)
        n_elements = y_pred.numel()
        BLOCK = 1024
        _mse_log_kernel[(1,)](
            y_pred,
            y_true,
            out,
            BLOCK=BLOCK,
        )
        mse = out / n_elements
        return torch.log(mse + 1e-8)
