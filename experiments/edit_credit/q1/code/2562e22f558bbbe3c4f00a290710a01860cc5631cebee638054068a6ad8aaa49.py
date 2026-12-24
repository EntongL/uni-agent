import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for off in tl.range(pid * BLOCK, n, step * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(X + offs, mask=mask, other=0.0)
        # exact gelu: 0.5*x*(1+erf(x/sqrt(2)))
        sqrt2 = tl.sqrt(2.0)
        erf = tl.math.erf(x / sqrt2)
        out = x * 0.5 * (1.0 + erf)
        tl.store(Out + offs, out, mask=mask)


@triton.jit
def _ce_kernel(Logits, Target, Out, num_classes, N, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    step = tl.num_programs(0)
    c = tl.arange(0, BLOCK)
    mask = c < num_classes
    for idx in tl.range(idx, N, step):
        ptr = Logits + idx * num_classes
        logits = tl.load(ptr + c, mask=mask, other=float('-inf')).to(tl.float32)
        t = tl.load(Target + idx)
        maxl = tl.max(logits)
        exps = tl.exp(logits - maxl)
        sumexp = tl.sum(exps)
        logp = logits - maxl - tl.log(sumexp)
        target_logp = tl.sum(tl.where(c == t, logp, 0.0))
        tl.store(Out + idx, -target_logp)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        xg = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        _gelu_kernel[(256,)](x, xg, n, BLOCK=BLOCK)

        H = xg.shape[2]
        W = xg.shape[3]
        N = H * W
        out = torch.empty(N, device=xg.device, dtype=torch.float32)
        BLOCK_C = triton.next_power_of_2(self.num_classes)
        _ce_kernel[(256,)](xg, target, out, self.num_classes, N, BLOCK=BLOCK_C)
        loss = out.sum() / N
        return loss
