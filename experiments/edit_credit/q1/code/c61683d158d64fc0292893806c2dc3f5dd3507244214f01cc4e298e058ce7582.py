import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(Y_PRED, Y_TRUE, OUT, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    yp = tl.load(Y_PRED + offs, mask=mask, other=0.0)
    yt = tl.load(Y_TRUE + offs, mask=mask, other=0.0)
    diff = yp - yt
    sum_sq = tl.sum(diff * diff, axis=0)
    mean = sum_sq / N
    val = tl.log(mean + 1e-8)
    tl.store(OUT, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        out = torch.empty((), device=y_pred.device, dtype=y_pred.dtype)
        n = y_pred.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _mse_log_kernel[grid](y_pred, y_true, out, n, BLOCK=block)
        return out
