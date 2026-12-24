import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_cross_entropy_kernel(X, Target, LossOut, Acc, C, N, TOTAL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    cmask = offs < C
    block_sum = 0.0
    for n in range(pid, TOTAL, num):
        b = n // N
        spatial = n % N
        # load raw logits and apply exact GELU (0.5*x*(1+erf(x/sqrt(2))))
        raw = tl.load(X + (b * C + offs) * N + spatial, mask=cmask, other=0.0)
        logits = 0.5 * raw * (1.0 + tl.erf(raw * 0.70710678118654752440))
        # masked lanes must be -inf so they do not contribute to log-sum-exp
        logits = tl.where(cmask, logits, float('-inf'))
        target = tl.load(Target + n)
        tmask = (offs == target) & cmask
        maxlogit = tl.max(logits, axis=0)
        exp = tl.exp(logits - maxlogit)
        sumexp = tl.sum(exp, axis=0)
        logsumexp = maxlogit + tl.log(sumexp)
        target_logit = tl.sum(tl.where(tmask, logits, 0.0), axis=0)
        loss_val = logsumexp - target_logit
        tl.store(LossOut + n, loss_val)
        block_sum += loss_val
    tl.atomic_add(Acc, block_sum)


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
        losses = torch.empty(total, device=device, dtype=x.dtype)
        acc = torch.zeros(1, device=device, dtype=torch.float32)

        _gelu_cross_entropy_kernel[(256,)](x, target, losses, acc, C, N, total, BLOCK=32, num_warps=4)

        # mean = sum / total ; total is a python int so this is a scalar, not a tensor op
        return acc[0] / total
