import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ce_gelu_kernel(X, Target, Loss, C, HW, B, BLOCK: tl.constexpr, CB: tl.constexpr):
    # X layout: [B, C, HW] (contiguous). Target layout: [B, HW].
    # Fused GELU + CrossEntropyLoss reduced to a single scalar inside the
    # kernel (single launch, no torch reduction).
    #
    # Each program owns a tile of `total = B*HW` positions (linear index i ->
    # b = i // HW, p = i % HW). For its tile it loads all C classes
    # (coalesced along HW) and computes each position's logsumexp exactly once.
    # Out-of-range entries are masked with a finite value (0.0) and excluded
    # from the accumulated sum, so no NaN is ever produced.
    total = B * HW
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    acc = 0.0
    co = tl.arange(0, CB)
    cmask = co < C
    for p0 in range(pid * BLOCK, total, num * BLOCK):
        poffs = p0 + tl.arange(0, BLOCK)
        pmask = poffs < total
        b = poffs // HW
        p = poffs % HW
        # [CB, BLOCK] all class logits for this tile's positions
        full = tl.load(X + co[:, None] * HW + b[None, :] * (C * HW) + p[None, :],
                       mask=cmask[:, None] & pmask[None, :], other=0.0)
        full = full * 0.5 * (1.0 + tl.erf(full * 0.7071067811865476))
        m = tl.max(full, axis=0)
        lse = m + tl.log(tl.sum(tl.exp(full - m[None, :]), axis=0))
        t = tl.load(Target + poffs, mask=pmask, other=0)
        sel = tl.sum(tl.where(co[:, None] == t[None, :], full, 0.0), axis=0)
        acc += tl.sum(tl.where(pmask, lse - sel, 0.0))
    tl.atomic_add(Loss, acc)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        device = x.device
        B, C, H, W = x.shape
        HW = H * W
        loss = torch.zeros((), device=device, dtype=x.dtype)
        _ce_gelu_kernel[(256,)](x, target, loss, C, HW, B, BLOCK=32, CB=32)
        return loss / (B * HW)


if __name__ == "__main__":
    import torch.nn.functional as F
    m = ModelNew(10)
    x = torch.randn(16, 10, 256, 256)
    target = torch.randint(10, (16, 256, 256))
    print(m(x, target))
    print(nn.CrossEntropyLoss()(F.gelu(x), target))
