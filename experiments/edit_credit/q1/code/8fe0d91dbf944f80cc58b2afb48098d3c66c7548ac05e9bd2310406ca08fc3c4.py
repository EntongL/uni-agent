import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_with_logits_loss_kernel(
    logits_ptr, targets_ptr, out_ptr, numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    logits = tl.load(logits_ptr + offs, mask=mask)
    targets = tl.load(targets_ptr + offs, mask=mask)
    # BCEWithLogitsLoss: max(x,0) - x*z + log(1 + exp(-|x|))
    loss = tl.maximum(logits, 0) - logits * targets + tl.log(1 + tl.exp(-tl.abs(logits)))
    # reduction mean
    total = tl.sum(loss)
    mean = total / numel
    # clip to [0, 1]
    clipped = tl.minimum(tl.maximum(mean, 0.0), 1.0)
    tl.store(out_ptr, clipped)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()

    def forward(self, logits, targets):
        numel = logits.numel()
        out = torch.empty((), device=logits.device, dtype=logits.dtype)
        BLOCK = 1024
        grid = (1,)
        _bce_with_logits_loss_kernel[grid](
            logits, targets, out, numel,
            BLOCK=BLOCK,
        )
        return out
