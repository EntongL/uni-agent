import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(
    y_pred, y_true, out, n_elements,
    BLOCK: tl.constexpr,
):
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        a = tl.load(y_pred + offs, mask=mask, other=0.0)
        b = tl.load(y_true + offs, mask=mask, other=0.0)
        d = a - b
        total += d * d
    result = tl.log(tl.sum(total) / n_elements + 1e-8)
    tl.store(out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        out = torch.empty(1, device=y_pred.device, dtype=torch.float32)
        n = y_pred.numel()
        BLOCK = 1024
        _mse_log_kernel[(1,)](y_pred, y_true, out, n, BLOCK=BLOCK)
        return out[0]
