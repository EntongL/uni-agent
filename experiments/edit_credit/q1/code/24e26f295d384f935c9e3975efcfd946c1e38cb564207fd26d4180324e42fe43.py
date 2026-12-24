import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Out, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        y = 0.5 * x * (1.0 + tl.erf(x * 0.70710678118654752440))
        tl.store(Out + offs, y, mask=mask)


@triton.jit
def _cross_entropy_kernel(Gelu, Target, LossOut, C, N, TOTAL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    cmask = offs < C
    for n in range(pid, TOTAL, num):
        b = n // N
        spatial = n % N
        logits = tl.load(Gelu + (b * C + offs) * N + spatial, mask=cmask, other=float('-inf'))
        target = tl.load(Target + n)
        tmask = (offs == target) & cmask
        maxlogit = tl.max(logits, axis=0)
        exp = tl.exp(logits - maxlogit)
        sumexp = tl.sum(exp, axis=0)
        logsumexp = maxlogit + tl.log(sumexp)
        target_logit = tl.sum(tl.where(tmask, logits, 0.0), axis=0)
        loss_val = logsumexp - target_logit
        tl.store(LossOut + n, loss_val)


@triton.jit
def _mean_kernel(LossOut, Out, n_elements, BLOCK: tl.constexpr):
    # single program reduces the per-sample losses into the mean
    total = 0.0
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        v = tl.load(LossOut + offs, mask=mask, other=0.0)
        total += tl.sum(v, axis=0)
    tl.store(Out, total / n_elements)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        C = self.num_classes
        x = x.contiguous()
        B, _, H, W = x.shape
        N = H * W
        numel = B * C * N
        total = B * N
        device = x.device
        gelu = torch.empty_like(x)
        loss = torch.empty(total, device=device, dtype=x.dtype)
        out = torch.empty(1, device=device, dtype=x.dtype)

        _gelu_kernel[(256,)](x, gelu, numel, BLOCK=1024, num_warps=4)
        _cross_entropy_kernel[(256,)](gelu, target, loss, C, N, total, BLOCK=32, num_warps=4)
        _mean_kernel[(1,)](loss, out, total, BLOCK=1024, num_warps=4)

        return out[0]
