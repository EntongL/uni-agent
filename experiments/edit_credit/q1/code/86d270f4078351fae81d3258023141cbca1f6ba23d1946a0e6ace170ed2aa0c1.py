import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_kernel(Y_PRED, Y_TRUE, OUT, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    pred = tl.load(Y_PRED + offs, mask=mask, other=0.0)
    true = tl.load(Y_TRUE + offs, mask=mask, other=0.0)
    diff = pred - true
    sum_sq = tl.sum(diff * diff, axis=0)
    # atomic add of the per-block sum of squares
    tl.atomic_add(OUT, sum_sq)


@triton.jit
def _log_kernel(SQ_SUM, COUNT, OUT, EPS: tl.constexpr):
    s = tl.load(SQ_SUM)
    count = tl.load(COUNT)
    loss = s / count
    res = tl.log(loss + EPS)
    tl.store(OUT, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-8

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        n = y_pred.numel()
        sq_sum = torch.zeros(1, device=y_pred.device, dtype=y_pred.dtype)
        count = torch.tensor([n], device=y_pred.device, dtype=y_pred.dtype)
        out = torch.empty(1, device=y_pred.device, dtype=y_pred.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _mse_kernel[grid](y_pred, y_true, sq_sum, n, BLOCK=BLOCK)
        _log_kernel[(1,)](sq_sum, count, out, EPS=self.eps)
        return out[0]
