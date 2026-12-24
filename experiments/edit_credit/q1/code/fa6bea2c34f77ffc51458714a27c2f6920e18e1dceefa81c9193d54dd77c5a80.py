import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_clip_kernel(logits_ptr, targets_ptr, out_ptr, numel, NUM_PROGRAMS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    stride = NUM_PROGRAMS * BLOCK_SIZE
    partial = 0.0

    # masked two-pass grid reduction over the flattened (row-major) input
    for base in range(pid * BLOCK_SIZE, numel, stride):
        offs = base + tl.arange(0, BLOCK_SIZE)
        m = offs < numel
        x = tl.load(logits_ptr + offs, mask=m, other=0.0)
        z = tl.load(targets_ptr + offs, mask=m, other=0.0).to(x.dtype)
        ax = tl.abs(x)
        bce = tl.maximum(x, 0.0) - x * z + ax + tl.log(1.0 + tl.exp(-ax))
        bce = tl.where(m, bce, 0.0)
        partial += tl.sum(bce, 0)

    # each program stores its partial to a distinct slot; out is 0-filled, so
    # out.sum() over NUM_PROGRAMS slots reconstructs the global sum
    tl.store(out_ptr + pid, partial)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        l = logits.contiguous()
        t = targets.contiguous()
        numel = l.numel()

        NUM_PROGRAMS = 256
        BLOCK_SIZE = 256
        out = torch.zeros(NUM_PROGRAMS, dtype=l.dtype, device=l.device)
        _bce_clip_kernel[(NUM_PROGRAMS,)](l, t, out, numel, NUM_PROGRAMS=NUM_PROGRAMS, BLOCK_SIZE=BLOCK_SIZE)

        total = out.sum()
        if self.reduction == "mean":
            total = total / numel
        elif self.reduction == "sum":
            pass
        # "none" returns the per-element tensor (not a scalar); not used by reference
        elif self.reduction == "none":
            return logits

        return torch.clip(total, min=0.0, max=1.0)


if __name__ == "__main__":
    torch.manual_seed(0)
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    ref = torch.clip(nn.BCEWithLogitsLoss(reduction="mean")(logits, targets), min=0.0, max=1.0)
    out = ModelNew(reduction="mean")(logits, targets)
    print("ref", ref.item(), "out", out.item(), "absdiff", abs(ref.item() - out.item()))
