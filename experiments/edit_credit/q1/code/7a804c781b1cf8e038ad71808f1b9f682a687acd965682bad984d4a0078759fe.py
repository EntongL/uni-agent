import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ce_loss_kernel(pred_ptr, tgt_ptr, out_ptr,
                    num_classes, n_elements,
                    BLOCK: tl.constexpr):
    """Cross entropy with log-softmax, per-row partial loss.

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
        scores = tl.load(pred_ptr + base + offs, mask=mask, other=float("-inf"))

        # log-softmax: log(softmax) = scores - logsumexp
        m = tl.max(scores, axis=0)
        m = tl.where(m == float("-inf"), 0.0, m)
        exps = tl.exp(scores - m)
        lse = tl.sum(exps, axis=0) + m

        target = tl.load(tgt_ptr + row)
        target_logprob = scores[target] - lse
        loss = -target_logprob

        tl.store(out_ptr + row, loss)
        row += nprog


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

        # Reduce the per-row partials to a scalar (matches mean CE).
        return partial.mean()
