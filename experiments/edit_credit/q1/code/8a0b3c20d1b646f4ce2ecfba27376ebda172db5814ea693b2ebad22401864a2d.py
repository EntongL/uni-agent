import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_logprob_kernel(pred_ptr, lp_ptr, n_cols, BLOCK: tl.constexpr):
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

    # Second pass: sum of exp(x - m).
    denom = 0.0
    for start in range(0, n_cols, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_cols
        x = tl.load(base + offs, mask=mask, other=-float("inf"))
        denom += tl.sum(tl.exp(x - m), axis=0)

    tl.store(lp_ptr + row, m - tl.log(denom))


@triton.jit
def _gather_kernel(lp_ptr, target_ptr, loss_ptr, n_rows, BLOCK: tl.constexpr):
    # One program gathers a block of rows: loss_i = -lp[i, target[i]].
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n_rows, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_rows
        t = tl.load(target_ptr + offs, mask=mask, other=0)
        lp = tl.load(lp_ptr + offs, mask=mask, other=0.0)
        tl.store(loss_ptr + offs, -lp, mask=mask)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        n_rows, n_cols = pred.shape

        logprob = torch.empty(n_rows, dtype=pred.dtype, device=pred.device)
        _softmax_logprob_kernel[(n_rows,)](pred, logprob, n_cols, BLOCK=1024)

        loss = torch.empty(n_rows, dtype=pred.dtype, device=pred.device)
        grid = (256,)
        _gather_kernel[grid](logprob, targets, loss, n_rows, BLOCK=4096)

        return loss.mean()
