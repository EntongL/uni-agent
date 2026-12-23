import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ce_loss_kernel(pred_ptr, tgt_ptr, partial_ptr, out_ptr,
                    num_classes, n_elements,
                    BLOCK: tl.constexpr, NPROG: tl.constexpr):
    """Single-launch mean cross-entropy.

    Stage A: a fixed grid of NPROG programs grid-strides over the rows.
    Each program computes the per-row loss (log-softmax gather of the target
    class) and writes it to partial_ptr[row].

    Stage B: after a grid barrier, program 0 sums the NPROG... (actually all
    n_elements) per-row partials and writes the mean to out_ptr (a scalar).
    """
    row = tl.program_id(0)
    nprog = tl.num_programs(0)

    # ---- Stage A: per-row loss, grid-stride over rows ----
    while row < n_elements:
        base = row * num_classes
        offs = tl.arange(0, BLOCK)
        mask = offs < num_classes

        # Masked-out slots are -inf so they do not affect max/sum.
        scores = tl.load(pred_ptr + base + offs, mask=mask, other=float("-inf"))

        # log-softmax: log(softmax) = scores - logsumexp
        m = tl.max(scores, axis=0)
        exps = tl.exp(scores - m)
        lse = tl.sum(exps, axis=0) + m

        target = tl.load(tgt_ptr + row)
        target_score = tl.load(pred_ptr + base + target)
        loss = -(target_score - lse)

        tl.store(partial_ptr + row, loss)
        row += nprog

    # ---- Barrier: ensure every per-row loss is written before reducing ----
    tl.debug_barrier()

    # ---- Stage B: program 0 reduces all per-row partials to the mean ----
    if tl.program_id(0) == 0:
        total = 0.0
        for i in range(0, n_elements, BLOCK):
            idx = i + tl.arange(0, BLOCK)
            msk = idx < n_elements
            vals = tl.load(partial_ptr + idx, mask=msk, other=0.0)
            total += tl.sum(vals, axis=0)
        tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        predictions = predictions.contiguous()
        targets = targets.contiguous()
        B, C = predictions.shape
        n_elements = B

        # Per-row partial losses (B floats) and a scalar accumulator.
        partial = torch.empty((B,), dtype=predictions.dtype, device=predictions.device)
        scalar = torch.empty((), dtype=predictions.dtype, device=predictions.device)

        BLOCK = triton.next_power_of_2(C)
        NPROG = 256

        # Single kernel launch: per-row losses + reduction to the mean.
        _ce_loss_kernel[(NPROG,)](
            predictions, targets, partial, scalar,
            C, n_elements,
            BLOCK=BLOCK, NPROG=NPROG,
        )

        # Mean CE = total / B
        return scalar / float(B)
