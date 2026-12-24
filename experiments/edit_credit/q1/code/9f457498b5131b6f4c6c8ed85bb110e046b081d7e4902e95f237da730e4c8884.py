import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(y_pred_ptr, y_true_ptr, out_ptr, numel, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(offs, offs + BLOCK, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < numel
        pred = tl.load(y_pred_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        truth = tl.load(y_true_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        diff = pred - truth
        acc += diff * diff
    mse = tl.sum(acc) / numel
    result = tl.log(mse + eps)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        numel = y_pred.numel()
        out = torch.empty((), device=y_pred.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (1,)
        _mse_log_kernel[grid](
            y_pred, y_true, out, numel, 1e-8, BLOCK=BLOCK
        )
        return out
