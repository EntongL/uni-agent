import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ce_loss_kernel(pred_ptr, tgt_ptr, out_ptr,
                    num_classes, n_elements,
                    BLOCK: tl.constexpr):
    """Cross entropy with log-softmax, per-row partial loss.

    Each program handles one row (one sample) via a grid-stride loop.
    It loads the whole row of class scores, computes log-softmax, gathers
    the target class log-prob, and stores the per-sample loss to out_ptr[row].
    """
    row = tl.program_id(0)
    nprog = tl.num_programs(0)

    while row < n_elements:
        base = row * num_classes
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
def _reduce_partial_kernel(src_ptr, out_ptr, n_elements,
                           BLOCK: tl.constexpr):
    """Stage 1: grid-stride sum of per-row partials into out_ptr[pid]."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = 0.0
    for i in range(pid * BLOCK, n_elements, nprog * BLOCK):
        idx = i + tl.arange(0, BLOCK)
        msk = idx < n_elements
        vals = tl.load(src_ptr + idx, mask=msk, other=0.0)
        total += tl.sum(vals, axis=0)
    tl.store(out_ptr + pid, total)


@triton.jit
def _reduce_final_kernel(src_ptr, out_ptr, n_partials,
                         BLOCK: tl.constexpr):
    """Stage 2: single program sums the per-program partials into a scalar."""
    offs = tl.arange(0, BLOCK)
    msk = offs < n_partials
    vals = tl.load(src_ptr + offs, mask=msk, other=0.0)
    total = tl.sum(vals, axis=0)
    tl.store(out_ptr, total)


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

        # Stage 1: 256 programs each sum a strided slice of the per-row
        # partials and write one partial sum each.
        NPROG = 256
        stage1 = torch.empty((NPROG,), dtype=predictions.dtype, device=predictions.device)
        RBLOCK = 1024
        _reduce_partial_kernel[(NPROG,)](partial, stage1, n_elements, BLOCK=RBLOCK)

        # Stage 2: single program sums the 256 stage-1 partials into a scalar.
        scalar = torch.empty((1,), dtype=predictions.dtype, device=predictions.device)
        _reduce_final_kernel[(1,)](stage1, scalar, NPROG, BLOCK=triton.next_power_of_2(NPROG))

        # Mean CE = total / B
        return scalar.squeeze() / float(B)
