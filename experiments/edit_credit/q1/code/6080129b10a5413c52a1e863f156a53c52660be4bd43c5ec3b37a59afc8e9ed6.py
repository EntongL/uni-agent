import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_ce_mean_kernel(X, Target, Loss, Out, C, N, total, BLOCK: tl.constexpr):
    # Fused GELU activation + per-position cross-entropy + global mean.
    # Grid is fixed at 256 programs; each program loops positions via
    # tl.num_programs(0) and accumulates a scalar loss sum. Program 0 reads the
    # per-position losses (written by this same kernel) and writes the mean.
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    cmask = offs < C
    acc = tl.zeros((), dtype=tl.float32)
    for n in range(pid, total, num):
        b = n // N
        spatial = n % N
        raw = tl.load(X + (b * C + offs) * N + spatial, mask=cmask, other=0.0)
        # exact GELU (erf form), matching F.gelu default
        gelu = 0.5 * raw * (1.0 + tl.erf(raw * 0.7071067811865476))
        target = tl.load(Target + n)
        tmask = (offs == target) & cmask
        maxlogit = tl.max(gelu, axis=0)
        exp = tl.exp(gelu - maxlogit)
        sumexp = tl.sum(exp, axis=0)
        logsumexp = maxlogit + tl.log(sumexp)
        target_logit = tl.sum(tl.where(tmask, gelu, 0.0), axis=0)
        loss_val = logsumexp - target_logit
        tl.store(Loss + n, loss_val)
        acc += loss_val

    if pid == 0:
        total_sum = acc
        for start in range(0, total, BLOCK):
            moffs = start + tl.arange(0, BLOCK)
            mmask = moffs < total
            total_sum += tl.sum(tl.load(Loss + moffs, mask=mmask, other=0.0), axis=0)
        tl.store(Out, total_sum / total)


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
        out = torch.empty(1, device=device, dtype=x.dtype)

        grid = (256,)
        _gelu_ce_mean_kernel[grid](x, target, loss, out, C, N, total, BLOCK=32, num_warps=4)

        return out
