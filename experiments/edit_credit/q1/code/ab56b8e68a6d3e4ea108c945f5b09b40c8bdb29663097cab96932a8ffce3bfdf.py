import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_log_kernel(
    y_pred, y_true, out, n_elements,
    BLOCK: tl.constexpr,
):
    # Grid-stride loop so a fixed grid can handle any input size.
    total = tl.zeros([BLOCK], dtype=tl.float32)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    step = tl.num_programs(0) * BLOCK
    while idx < n_elements:
        mask = idx < n_elements
        a = tl.load(y_pred + idx, mask=mask, other=0.0)
        b = tl.load(y_true + idx, mask=mask, other=0.0)
        d = a - b
        total += d * d
        idx += step
    sum_sq = tl.sum(total)
    result = tl.log(sum_sq / n_elements + 1e-8)
    tl.store(out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        out = torch.empty(1, device=y_pred.device, dtype=torch.float32)
        n = y_pred.numel()
        BLOCK = 1024
        _mse_log_kernel[(256,)](y_pred, y_true, out, n, BLOCK=BLOCK)
        return out[0]
