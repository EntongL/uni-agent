import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_kernel(y_pred, y_true, partial, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        idx = i + tl.arange(0, BLOCK)
        mask = idx < N
        a = tl.load(y_pred + idx, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(y_true + idx, mask=mask, other=0.0).to(tl.float32)
        d = a - b
        acc += d * d
    tl.atomic_add(partial, tl.sum(acc))


@triton.jit
def _log_kernel(partial, out, N):
    val = tl.load(partial)
    mse = val / N
    tl.store(out, tl.log(mse + 1e-8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        n = y_pred.numel()
        out = torch.empty((), device=y_pred.device, dtype=torch.float32)
        partial = torch.zeros((), device=y_pred.device, dtype=torch.float32)
        _mse_kernel[(256,)](y_pred, y_true, partial, n, BLOCK=128)
        _log_kernel[(1,)](partial, out, n)
        return out
