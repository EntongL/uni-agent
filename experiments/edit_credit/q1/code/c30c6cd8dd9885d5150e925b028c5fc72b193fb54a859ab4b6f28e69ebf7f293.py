import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(
    y_pred_ptr,
    y_true_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK
    mask = offs < n_elements
    pred = tl.load(y_pred_ptr + offs, mask=mask, other=0.0)
    target = tl.load(y_true_ptr + offs, mask=mask, other=0.0)
    diff = pred - target
    sum_sq = tl.sum(diff * diff)
    tl.atomic_add(out_ptr, sum_sq)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        out = torch.empty(1, device=y_pred.device, dtype=y_pred.dtype)
        out.zero_()
        n_elements = y_pred.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _mse_log_kernel[grid](
            y_pred,
            y_true,
            out,
            n_elements,
            BLOCK=BLOCK,
        )
        mse = out / n_elements
        return torch.log(mse + 1e-8)
