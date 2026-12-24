import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_partial_kernel(y_pred, y_true, partial, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(offs, N, tl.num_programs(0) * BLOCK):
        idx = i + tl.arange(0, BLOCK)
        mask = idx < N
        a = tl.load(y_pred + idx, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(y_true + idx, mask=mask, other=0.0).to(tl.float32)
        d = a - b
        acc += d * d
    tl.store(partial + pid, tl.sum(acc))


@triton.jit
def _log_reduce_kernel(partial, out, N, NUM: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < NUM
    vals = tl.load(partial + offs, mask=mask, other=0.0)
    mse = tl.sum(vals) / N
    res = tl.log(mse + 1e-8)
    tl.store(out, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        out = torch.empty((), device=y_pred.device, dtype=torch.float32)
        n = y_pred.numel()
        partial = torch.empty(256, device=y_pred.device, dtype=torch.float32)
        _mse_partial_kernel[(256,)](y_pred, y_true, partial, n, BLOCK=128)
        _log_reduce_kernel[(1,)](partial, out, n, NUM=256, BLOCK=256)
        return out
