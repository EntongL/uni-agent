import torch
import triton
import triton.language as tl


@triton.jit
def _bce_with_logits_loss_mean_kernel(logits_ptr, targets_ptr, out_ptr, total, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    z = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    y = tl.load(targets_ptr + offs, mask=mask, other=0.0)
    abs_z = tl.abs(z)
    # numerically-stable BCEWithLogits per-element loss:
    # max(z, 0) - z * y + log(1 + exp(-|z|))
    loss = tl.maximum(z, 0.0) - z * y + tl.log(1.0 + tl.exp(-abs_z))
    total_loss = tl.sum(loss) / total
    total_loss = tl.minimum(tl.maximum(total_loss, 0.0), 1.0)
    tl.store(out_ptr, total_loss.to(out_ptr.dtype.element_type))


class ModelNew(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        out = torch.empty((), device=logits.device, dtype=logits.dtype)
        total = logits.numel()
        block = triton.next_power_of_2(total)
        _bce_with_logits_loss_mean_kernel[(1,)](logits, targets, out, total, BLOCK=block)
        return out
