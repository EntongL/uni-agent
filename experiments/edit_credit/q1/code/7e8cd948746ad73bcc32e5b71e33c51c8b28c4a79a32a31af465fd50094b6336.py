import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(y_pred, y_true, out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    count = 0
    for i in range(offs, N, tl.num_programs(0) * BLOCK):
        idx = i + tl.arange(0, BLOCK)
        mask = idx < N
        a = tl.load(y_pred + idx, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(y_true + idx, mask=mask, other=0.0).to(tl.float32)
        d = a - b
        acc += d * d
        count += tl.sum(mask.to(tl.float32))
    mse = tl.sum(acc) / count
    res = tl.log(mse + 1e-8)
    tl.store(out, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        out = torch.empty((), device=y_pred.device, dtype=torch.float32)
        n = y_pred.numel()
        grid = (256,)
        _mse_log_kernel[grid](y_pred, y_true, out, n, BLOCK=128)
        return out
