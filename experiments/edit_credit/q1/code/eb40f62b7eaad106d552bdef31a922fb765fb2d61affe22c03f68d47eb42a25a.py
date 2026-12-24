import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ce_loss_kernel(pred_ptr, tgt_ptr, out_ptr,
                    num_classes, n_elements,
                    BLOCK: tl.constexpr):
    """Cross entropy with log-softmax, mean reduction.

    Each program handles one row (one sample). It loads the whole row of
    class scores, computes log-softmax, gathers the target class log-prob,
    and stores the per-sample loss to out_ptr[row].
    """
    row = tl.program_id(0)
    nprog = tl.num_programs(0)

    # Grid-stride over rows: only rows in [row, row+nprog, ...) are ours.
    while row < n_elements:
        base = row * num_classes
        # Load the entire row of scores.
        offs = tl.arange(0, BLOCK)
        mask = offs < num_classes

        # Masked-out slots must be -inf so they do not affect max/sum.
        scores = tl.load(pred_ptr + base + offs, mask=mask, other=float("-inf"))

        # log-softmax: log(softmax) = scores - logsumexp
        m = tl.max(scores, axis=0)
        exps = tl.exp(scores - m)
        lse = tl.sum(exps, axis=0) + m

        # Gather the target class score directly by pointer.
        target = tl.load(tgt_ptr + row)
        target_score = tl.load(pred_ptr + base + target)
        target_logprob = target_score - lse
        loss = -target_logprob

        tl.store(out_ptr + row, loss)
        row += nprog


@triton.jit
def _reduce_kernel(src_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    """Sum per-row partial losses over rows [pid*BLOCK, ...) and write mean."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = 0.0
    start = pid * BLOCK
    for i in range(0, n_elements, nprog * BLOCK):
        idx = start + i + tl.arange(0, BLOCK)
        msk = idx < n_elements
        vals = tl.load(src_ptr + idx, mask=msk, other=0.0)
        total += tl.sum(vals, axis=0)
    tl.store(out_ptr + pid, total)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        predictions = predictions.contiguous()
        targets = targets.contiguous()
        B, C = predictions.shape
        n_elements = B

        # out buffer holds per-row partial losses (B floats)
        partial = torch.empty((B,), dtype=predictions.dtype, device=predictions.device)

        BLOCK = triton.next_power_of_2(C)

        # Fixed grid of 256 programs; grid-stride over rows inside the kernel.
        grid = (256,)
        _ce_loss_kernel[grid](
            predictions, targets, partial,
            C, n_elements,
            BLOCK=BLOCK,
        )

        # Reduce the per-row partials to a single scalar (mean CE).
        scalar = torch.empty((1,), dtype=predictions.dtype, device=predictions.device)
        RBLOCK = 1024
        _reduce_kernel[(256,)](partial, scalar, n_elements, BLOCK=RBLOCK)
        return scalar
