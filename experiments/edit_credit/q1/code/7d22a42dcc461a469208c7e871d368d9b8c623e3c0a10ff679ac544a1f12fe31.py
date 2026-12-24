import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_elementwise_kernel(logits_ptr, targets_ptr, out_ptr, total,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(logits_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(targets_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Per-element BCE-with-logits loss, numerically stable form:
    #   max(x, 0) - x*z + log(1 + exp(-|x|))
    absx = tl.abs(x)
    log_term = tl.log(1.0 + tl.exp(-absx))
    loss = tl.maximum(x, 0.0) - x * z + log_term
    tl.store(out_ptr + offs, loss, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        total = logits.numel()
        device = logits.device
        # Per-element BCE-with-logits loss computed by a single Triton kernel.
        elem = torch.empty((total,), device=device, dtype=torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _bce_elementwise_kernel[grid](logits, targets, elem, total,
                                      BLOCK_SIZE=BLOCK_SIZE)
        # Final reduction (mean) and clip to [0, 1].
        loss = elem.mean()
        clipped = torch.clip(loss, min=0.0, max=1.0).to(logits.dtype)
        return clipped


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
