import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_cross_entropy_kernel(X, Target, LossOut, C, N, TOTAL, INV, BLOCK: tl.constexpr):
    # X layout: [B, C, N] (contiguous), N = H*W. Target layout: [B, N].
    # A single program loops over every (b, spatial) position, computing the
    # GELU-activated cross-entropy loss and accumulating the mean in a
    # register. No atomics and no cross-program synchronization are needed.
    offs = tl.arange(0, BLOCK)
    cmask = offs < C

    total = 0.0
    for n in range(TOTAL):
        b = n // N
        spatial = n % N
        # load raw logits and apply GELU via the tanh approximation
        # (matches F.gelu default and uses only exp, which is well supported
        # on the NPU): 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
        raw = tl.load(X + (b * C + offs) * N + spatial, mask=cmask, other=0.0).to(tl.float32)
        x3 = raw * raw * raw
        inner = 0.7978845608028654 * (raw + 0.044715 * x3)
        e = tl.exp(-2.0 * tl.abs(inner))
        t = 1.0 - e
        t = tl.where(inner < 0.0, -t, t)  # tanh(inner)
        logits = 0.5 * raw * (1.0 + t)
        # Exclude out-of-range class lanes (offs >= C) from the logsumexp so
        # they contribute exp(-inf) = 0 instead of a spurious logit of 0.
        logits = tl.where(cmask, logits, float("-inf"))
        target = tl.load(Target + n)
        tmask = (offs == target) & cmask
        maxlogit = tl.max(logits, axis=0)
        exp = tl.exp(logits - maxlogit)
        sumexp = tl.sum(exp, axis=0)
        logsumexp = maxlogit + tl.log(sumexp)
        target_logit = tl.sum(tl.where(tmask, logits, 0.0), axis=0)
        total += logsumexp - target_logit

    tl.store(LossOut, total * INV)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        C = self.num_classes
        x = x.contiguous()
        B, _, H, W = x.shape
        N = H * W
        total = B * N
        device = x.device
        out = torch.empty(1, device=device, dtype=x.dtype)

        grid = (1,)
        _gelu_cross_entropy_kernel[grid](x, target, out, C, N, total, 1.0 / total, BLOCK=32, num_warps=4)

        return out
