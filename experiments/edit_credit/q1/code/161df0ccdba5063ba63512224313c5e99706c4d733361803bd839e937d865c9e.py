import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(
    y_pred, y_true, out, n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(y_pred + offs, mask=mask, other=0.0)
    b = tl.load(y_true + offs, mask=mask, other=0.0)
    diff = a - b
    tl.atomic_add(out + 0, tl.sum(diff * diff))


@triton.jit
def _final_kernel(
    partial, y_pred, out, n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(y_pred + offs, mask=mask, other=0.0)
    tl.store(out + offs, a, mask=mask)
    sum_sq = tl.load(partial + 0)
    mse = sum_sq / n_elements
    result = tl.log(mse + 1e-8)
    tl.store(out + n_elements, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        n = y_pred.numel()
        out = torch.empty(n + 1, device=y_pred.device, dtype=torch.float32)
        partial = torch.zeros(1, device=y_pred.device, dtype=torch.float32)
        BLOCK = 1024
        grid = ((n + BLOCK - 1) // BLOCK,)
        _partial_kernel[grid](y_pred, y_true, partial, n, BLOCK=BLOCK)
        _final_kernel[(1,)](partial, y_pred, out, n, BLOCK=BLOCK)
        return out[n]
