import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(y_pred, y_true, out, numel, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, tl.cdiv(numel, BLOCK)):
        idx = i * BLOCK
        mask = idx < numel
        a = tl.load(y_pred + idx, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(y_true + idx, mask=mask, other=0.0).to(tl.float32)
        d = a - b
        acc += tl.where(mask, d * d, 0.0)
    mse = tl.sum(acc, axis=0) / numel
    tl.store(out, tl.log(mse + 1e-8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        numel = y_pred.numel()
        out = torch.empty((1,), dtype=torch.float32, device=y_pred.device)
        _mse_log_kernel[(1,)](y_pred, y_true, out, numel, BLOCK=1024)
        # out is a 1-elem tensor; reshape to scalar to match reference's 0-dim log()
        return out.reshape(())
