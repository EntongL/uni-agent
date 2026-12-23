import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ce_loss_kernel(pred_ptr, target_ptr, loss_ptr, n_cols, BLOCK: tl.constexpr):
    # One program handles one row (one sample).
    row = tl.program_id(0)
    base = pred_ptr + row * n_cols

    # First pass: max for numerical stability.
    m = -float("inf")
    for start in range(0, n_cols, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_cols
        x = tl.load(base + offs, mask=mask, other=-float("inf"))
        m = tl.maximum(m, tl.max(x, axis=0))

    # Target class index for this row.
    t = tl.load(target_ptr + row)

    # Second pass: sum of exp(x - m) and the target class value.
    denom = 0.0
    x_target = 0.0
    for start in range(0, n_cols, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_cols
        x = tl.load(base + offs, mask=mask, other=-float("inf"))
        denom += tl.sum(tl.exp(x - m), axis=0)
        x_target += tl.sum(tl.where(offs == t, x, 0.0), axis=0)

    # Cross entropy for this sample: logsumexp - x_target.
    loss = m + tl.log(denom) - x_target
    tl.store(loss_ptr + row, loss)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        n_rows, n_cols = pred.shape

        loss = torch.empty(n_rows, dtype=pred.dtype, device=pred.device)
        _ce_loss_kernel[(n_rows,)](pred, targets, loss, n_cols, BLOCK=1024)

        return loss.mean()
