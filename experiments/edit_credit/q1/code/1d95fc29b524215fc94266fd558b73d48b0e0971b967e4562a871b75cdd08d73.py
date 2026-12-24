import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_mean_clip_kernel(logits_ptr, targets_ptr, out_ptr, n_elements,
                          BLOCK_SIZE: tl.constexpr):
    # Single program loops over the flattened (logits, targets) tensors in
    # tiles, accumulating the sum of the per-element BCE-with-logits loss.
    # The mean is then computed and clipped to [0,1] inside the kernel and
    # stored as a 0-dim scalar.
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    total = 0.0
    count = 0.0
    for start in range(0, n_elements, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        logits = tl.load(logits_ptr + offsets, mask=mask)
        targets = tl.load(targets_ptr + offsets, mask=mask)

        # stable BCE-with-logits: max(x,0) - x*z + log(1 + exp(-|x|))
        abs_x = tl.abs(logits)
        bce = tl.maximum(logits, 0.0) - logits * targets + tl.log(1.0 + tl.exp(-abs_x))

        acc = tl.where(mask, bce, 0.0)
        total += tl.sum(acc)
        count += tl.sum(tl.where(mask, 1.0, 0.0))

    mean = total / count
    mean = tl.maximum(mean, 0.0)
    mean = tl.minimum(mean, 1.0)
    tl.store(out_ptr, mean)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        n_elements = logits.numel()
        out = torch.empty((), device=logits.device, dtype=logits.dtype)
        _bce_mean_clip_kernel[(256,)](logits, targets, out, n_elements,
                                      BLOCK_SIZE=1024)
        return out


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
