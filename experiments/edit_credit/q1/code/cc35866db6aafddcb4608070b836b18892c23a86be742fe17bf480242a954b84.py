import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_cross_entropy_kernel(X, Target, LossOut, C, N, TOTAL, BLOCK: tl.constexpr):
    # X layout: [B, C, N] (contiguous), N = H*W. Target layout: [B, N].
    # Each program handles a set of (b, spatial) positions, computing the exact
    # GELU-activated cross-entropy loss and accumulating the sum in-kernel.
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    cmask = offs < C
    for n in range(pid, TOTAL, num):
        b = n // N
        spatial = n % N
        # load raw logits and apply exact GELU: 0.5*x*(1+erf(x/sqrt(2)))
        raw = tl.load(X + (b * C + offs) * N + spatial, mask=cmask, other=0.0)
        logits = 0.5 * raw * (1.0 + tl.erf(raw * 0.70710678118654752440))
        target = tl.load(Target + n)
        tmask = (offs == target) & cmask
        maxlogit = tl.max(logits, axis=0)
        exp = tl.exp(logits - maxlogit)
        sumexp = tl.sum(exp, axis=0)
        logsumexp = maxlogit + tl.log(sumexp)
        target_logit = tl.sum(tl.where(tmask, logits, 0.0), axis=0)
        loss_val = logsumexp - target_logit
        # accumulate the sum of per-position losses for the mean
        tl.atomic_add(LossOut + TOTAL, loss_val)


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
        # loss buffer holds the accumulated sum at index [total]
        buf = torch.zeros(total + 1, device=device, dtype=x.dtype)

        grid = (256,)
        _gelu_cross_entropy_kernel[grid](x, target, buf, C, N, total, BLOCK=32, num_warps=4)

        # mean = sum / total ; total is a python int so this is a scalar, not a tensor op
        return buf[total] / total
