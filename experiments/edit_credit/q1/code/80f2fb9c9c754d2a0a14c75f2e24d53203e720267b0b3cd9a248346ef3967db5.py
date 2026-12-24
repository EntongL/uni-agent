import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(
    y_pred, y_true, out, numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    pred = tl.load(y_pred + offs, mask=mask, other=0.0)
    truth = tl.load(y_true + offs, mask=mask, other=0.0)
    diff = pred - truth
    sq = tl.sum(diff * diff, axis=0)
    tl.store(out + pid, sq)


@triton.jit
def _finalize_kernel(mse_partials, out, numel, count):
    total = tl.sum(mse_partials, axis=0)
    mse = total / numel
    tl.store(out, tl.log(mse + 1e-8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        numel = y_pred.numel()
        out = torch.empty(y_pred.shape, dtype=torch.float32, device=y_pred.device)
        BLOCK = 256
        count = (numel + BLOCK - 1) // BLOCK
        partials = torch.empty(count, dtype=torch.float32, device=y_pred.device)
        _mse_log_kernel[(count,)](y_pred, y_true, partials, numel, BLOCK=BLOCK)
        _finalize_kernel[(1,)](partials, out, numel, count)
        return out
