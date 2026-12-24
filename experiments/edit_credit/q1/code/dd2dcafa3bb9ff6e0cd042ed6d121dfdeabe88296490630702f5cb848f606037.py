import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_cross_entropy_kernel(X, Target, LossOut, C, N, TOTAL, INV, BLOCK: tl.constexpr):
    # X layout: [B, C, N] (contiguous), N = H*W. Target layout: [B, N].
    # All 256 programs are resident, so a spin barrier lets each program write
    # its partial sum and then program 0 reduce them into the scalar mean.
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    cmask = offs < C

    partial = 0.0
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
        partial += logsumexp - target_logit

    # write this program's partial sum (slot 0 is reserved for the final mean)
    tl.store(LossOut + 1 + pid, partial)
    # spin until every program has published its partial sum
    while tl.load(LossOut + 1 + (pid + 1) % num, volatile=True) == 0.0:
        pass

    if pid == 0:
        total = 0.0
        for p in range(num):
            total += tl.load(LossOut + 1 + p)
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
        # slot 0 holds the final scalar mean; slots 1..256 hold per-program partials
        buf = torch.zeros(257, device=device, dtype=x.dtype)

        grid = (256,)
        _gelu_cross_entropy_kernel[grid](x, target, buf, C, N, total, 1.0 / total, BLOCK=32, num_warps=4)

        return buf[0]
