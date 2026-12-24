import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(
    y_pred, y_true, out, numel,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, numel, BLOCK):
        idx = start + offs
        mask = idx < numel
        pred = tl.load(y_pred + idx, mask=mask, other=0.0)
        truth = tl.load(y_true + idx, mask=mask, other=0.0)
        diff = pred - truth
        total += diff * diff
    mse = tl.sum(total, axis=0) / numel
    tl.store(out, tl.log(mse + 1e-8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        numel = y_pred.numel()
        out = torch.empty(y_pred.shape, dtype=torch.float32, device=y_pred.device)
        _mse_log_kernel[(1,)](y_pred, y_true, out, numel, BLOCK=256)
        return out
