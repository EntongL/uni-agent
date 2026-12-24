import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_gelu_ce_kernel(X, Target, Loss, Total, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    C = X.shape[1]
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
        tl.store(Loss + n, loss_val)


@triton.jit
def _reduce_kernel(Loss, Total, Out, BLOCK: tl.constexpr):
    acc = 0.0
    for start in range(0, Total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < Total
        v = tl.load(Loss + offs, mask=mask, other=0.0)
        acc += tl.sum(v, axis=0)
    tl.store(Out, acc / Total)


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
        loss = torch.empty(total, device=device, dtype=x.dtype)
        out = torch.empty((), device=device, dtype=x.dtype)

        grid_ce = (256,)
        _fused_gelu_ce_kernel[grid_ce](x, target, loss, total, N, BLOCK=32, num_warps=4)
        _reduce_kernel[(1,)](loss, total, out, BLOCK=1024, num_warps=4)

        return out
