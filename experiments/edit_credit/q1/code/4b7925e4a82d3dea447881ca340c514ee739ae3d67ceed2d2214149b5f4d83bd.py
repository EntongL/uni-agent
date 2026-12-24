import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    # exact gelu: 0.5*x*(1+erf(x/sqrt(2)))
    x05 = x * 0.5
    sqrt2 = tl.sqrt(2.0)
    erf = tl.math.erf(x / sqrt2)
    out = x05 * (1.0 + erf)
    tl.store(Out + offs, out, mask=mask)


@triton.jit
def _ce_kernel(Logits, Target, Out, num_classes, height, width, BLOCK: tl.constexpr):
    # one program per spatial location; loop over classes
    idx = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    mask = c < num_classes
    ptr = Logits + idx * num_classes
    logits = tl.load(ptr + c, mask=mask, other=float('-inf'))
    t = tl.load(Target + idx)
    maxl = tl.max(logits)
    exps = tl.exp(logits - maxl)
    sumexp = tl.sum(exps)
    logp = logits - maxl - tl.log(sumexp)
    tl_store_val = -logp
    # select the target log-prob
    target_logp = tl.sum(tl.where(c == t, logp, 0.0))
    tl.store(Out + idx, target_logp)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        xg = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _gelu_kernel[grid](x, xg, n, BLOCK=BLOCK)

        H = xg.shape[2]
        W = xg.shape[3]
        N = H * W
        out = torch.empty(N, device=xg.device, dtype=xg.dtype)
        BLOCK_C = triton.next_power_of_2(self.num_classes)
        _ce_kernel[(N,)](xg, target, out, self.num_classes, H, W, BLOCK=BLOCK_C)
        loss = out.mean()
        return loss
