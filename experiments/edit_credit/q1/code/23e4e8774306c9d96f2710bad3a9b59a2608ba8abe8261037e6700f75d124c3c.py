import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_gelu_ce_kernel(X, Target, Out, Total, N, C, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    cmask = offs < C
    for n in range(pid, Total, num):
        b = n // N
        spatial = n % N
        base = (b * C + offs) * N + spatial
        x = tl.load(X + base, mask=cmask, other=0.0)
        # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        logit = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        target = tl.load(Target + n)
        tmask = (offs == target) & cmask
        maxlogit = tl.max(logit, axis=0)
        exp = tl.exp(logit - maxlogit)
        sumexp = tl.sum(exp, axis=0)
        logsumexp = maxlogit + tl.log(sumexp)
        target_logit = tl.sum(tl.where(tmask, logit, 0.0), axis=0)
        loss_val = logsumexp - target_logit
        tl.atomic_add(Out, loss_val)
    if pid == 0:
        tl.store(Out, tl.load(Out) / Total)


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
        out = torch.zeros((), device=device, dtype=x.dtype)

        grid = (256,)
        _fused_gelu_ce_kernel[grid](x, target, out, total, N, C, BLOCK=32, num_warps=4)

        return out
