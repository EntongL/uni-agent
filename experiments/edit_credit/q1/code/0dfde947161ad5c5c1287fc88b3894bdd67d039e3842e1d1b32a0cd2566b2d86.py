import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ce_gelu_kernel(X, Target, Loss, N, C: tl.constexpr, BLOCK: tl.constexpr):
    # Fused GELU + CrossEntropyLoss reduced to a single scalar inside the
    # kernel (single launch, no torch reduction).
    #
    # The tensor is laid out as [C, N] (leading channel dim, N = rest flattened).
    # Grid over C channels (each program owns one channel c). For every
    # position it loads all C channel logits, computes the per-position
    # logsumexp over C (identical in every program) and adds the NLL of its
    # own channel when that channel is the target. Summing all programs yields
    # sum_{pos} NLL. Out-of-range entries use a finite value (0.0) and are
    # excluded from the accumulated sum, so no NaN is produced.
    c = tl.program_id(0)
    co = tl.arange(0, C)
    cmask = co == c
    acc = 0.0
    for n0 in range(0, N, BLOCK):
        noffs = n0 + tl.arange(0, BLOCK)
        pmask = noffs < N
        full = tl.load(X + co[:, None] * N + noffs[None, :],
                       mask=pmask[None, :], other=0.0)
        full = full * 0.5 * (1.0 + tl.erf(full * 0.7071067811865476))
        m = tl.max(full, axis=0)
        lse = m + tl.log(tl.sum(tl.exp(full - m[None, :]), axis=0))
        t = tl.load(Target + noffs, mask=pmask, other=0)
        own = tl.sum(tl.where(cmask[:, None], full, 0.0), axis=0)
        acc += tl.sum(tl.where(pmask & (t == c), lse - own, 0.0))
    tl.atomic_add(Loss, acc)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        device = x.device
        C, B, H, W = x.shape
        N = B * H * W
        loss = torch.zeros((), device=device, dtype=x.dtype)
        _ce_gelu_kernel[(C,)](x, target, loss, N, C, BLOCK=256)
        return loss / N


if __name__ == "__main__":
    import torch.nn.functional as F
    m = ModelNew(10)
    x = torch.randn(16, 10, 256, 256)
    target = torch.randint(10, (16, 256, 256))
    print(m(x, target))
    print(nn.CrossEntropyLoss()(F.gelu(x), target))
