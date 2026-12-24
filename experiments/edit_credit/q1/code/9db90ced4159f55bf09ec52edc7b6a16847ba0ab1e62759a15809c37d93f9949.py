import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(y_pred, y_true, out, numel, BLOCK: tl.constexpr, SUM: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, tl.cdiv(numel, BLOCK)):
        idx = i * BLOCK
        mask = idx < numel
        a = tl.load(y_pred + idx, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(y_true + idx, mask=mask, other=0.0).to(tl.float32)
        d = a - b
        acc += d * d
    s = tl.sum(acc, axis=0)
    mse = s / numel if (SUM == 0) else s
    tl.store(out, tl.log(mse + 1e-8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        numel = y_pred.numel()
        out = torch.empty((), dtype=torch.float32, device=y_pred.device)
        _mse_log_kernel[(1,)](y_pred, y_true, out, numel, BLOCK=1024, SUM=1)
        return out
