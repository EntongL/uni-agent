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
        # exact GELU (erf form), matching F.gelu default
        y = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
        tl.store(Out + offs, y, mask=mask)


@triton.jit
def _cross_entropy_kernel(Gelu, Target, Loss, C, N, TOTAL, BLOCK: tl.constexpr):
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
        tl.store(Loss + n, loss_val)


@triton.jit
def _mean_kernel(Loss, Mean, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(pid * BLOCK, total, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        acc += tl.load(Loss + offs, mask=mask, other=0.0)
    total_sum = tl.sum(acc, axis=0)
    if pid == 0:
        tl.store(Mean, total_sum / total)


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

        BLOCK_G = 1024
        grid_g = (256,)
        _gelu_kernel[grid_g](x, gelu, numel, BLOCK=BLOCK_G, num_warps=4)

        loss = torch.empty(total, device=device, dtype=x.dtype)
        grid_ce = (256,)
        _cross_entropy_kernel[grid_ce](gelu, target, loss, C, N, total, BLOCK=32, num_warps=4)

        mean = torch.empty(1, device=device, dtype=x.dtype)
        _mean_kernel[(1,)](loss, mean, total, BLOCK=1024, num_warps=4)

        return mean
