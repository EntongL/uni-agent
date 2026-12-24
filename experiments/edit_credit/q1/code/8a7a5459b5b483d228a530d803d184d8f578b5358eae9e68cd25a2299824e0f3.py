import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(
    y_pred, y_true, out, n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK
    mask = offs < n_elements
    a = tl.load(y_pred + offs, mask=mask, other=0.0)
    b = tl.load(y_true + offs, mask=mask, other=0.0)
    diff = a - b
    sum_sq = tl.sum(diff * diff, axis=0)
    # atomic add into out[0] (sum of squares) and out[1] (count)
    tl.atomic_add(out + 0, sum_sq)
    tl.atomic_add(out + 1, tl.sum(tl.where(mask, 1.0, 0.0), axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        out = torch.empty(2, device=y_pred.device, dtype=torch.float32)
        out.zero_()
        n = y_pred.numel()
        BLOCK = 1024
        grid = ((n + BLOCK - 1) // BLOCK,)
        _mse_log_kernel[grid](y_pred, y_true, out, n, BLOCK=BLOCK)
        sum_sq = out[0]
        count = out[1]
        mse = sum_sq / count
        return torch.log(mse + 1e-8)
