import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_clip_kernel(logits_ptr, targets_ptr, out_ptr, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    l = tl.load(logits_ptr + offsets, mask=mask, other=0.0)
    t = tl.load(targets_ptr + offsets, mask=mask, other=0.0).to(l.dtype)

    # numerically stable BCE with logits:
    # loss = max(x,0) - x*z + log(1 + exp(-|x|))
    abs_l = tl.abs(l)
    softplus = abs_l + tl.log(1.0 + tl.exp(-abs_l))
    loss = tl.maximum(l, 0.0) - l * t + softplus
    loss = tl.where(mask, loss, 0.0)
    tl.store(out_ptr + offsets, loss)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        flat_logits = logits.view(-1)
        flat_targets = targets.view(-1)
        numel = flat_logits.numel()
        loss = torch.empty_like(flat_logits)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _bce_clip_kernel[grid](flat_logits, flat_targets, loss, numel, BLOCK_SIZE=BLOCK_SIZE)

        if self.reduction == "mean":
            total = loss.mean()
        elif self.reduction == "sum":
            total = loss.sum()
        else:
            total = loss

        return torch.clip(total, min=0.0, max=1.0)


if __name__ == "__main__":
    torch.manual_seed(0)
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    ref = nn.BCEWithLogitsLoss(reduction="mean")(logits, targets)
    ref = torch.clip(ref, min=0.0, max=1.0)
    out = ModelNew(reduction="mean")(logits, targets)
    print("ref", ref.item(), "out", out.item(), "absdiff", abs(ref.item() - out.item()))
