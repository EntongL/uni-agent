import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_mean_clip_kernel(logits_ptr, targets_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # logits and targets are 2D [rows, cols], row-major, contiguous
    total = N  # total number of elements
    # sum of elementwise BCE over all elements
    acc = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(logits_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(targets_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        # BCEWithLogitsLoss elementwise: max(x,0) - x*y + log(1 + exp(-|x|))
        loss = tl.maximum(x, 0.0) - x * y + tl.log(1.0 + tl.exp(-tl.abs(x)))
        acc += tl.sum(loss, axis=0)
    # mean reduction
    result = acc / N
    # clip to [0, 1]
    result = tl.minimum(tl.maximum(result, 0.0), 1.0)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        out = torch.empty((), device=logits.device, dtype=torch.float32)
        N = logits.numel()
        BLOCK = 4096
        grid = (1,)
        _bce_mean_clip_kernel[grid](logits, targets, out, N, BLOCK=BLOCK)
        return out
