import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x * tl.sigmoid(x)
    tl.store(Out + offs, y, mask=mask)


@triton.jit
def _kl_div_loss_kernel(Silu, Target, N, BATCH, OUT, BLOCK: tl.constexpr):
    # total = sum over all elements of target * (silu - log(silu))
    # loss = total / BATCH  (batchmean)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    s = tl.load(Silu + offs, mask=mask, other=1.0)
    t = tl.load(Target + offs, mask=mask, other=0.0)
    total = tl.sum(t * (s - tl.log(s)))
    tl.store(OUT, total / BATCH)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        silu = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = ((N + BLOCK - 1) // BLOCK,)
        _silu_kernel[grid](x, silu, N, BLOCK=BLOCK)
        loss = torch.empty((), device=x.device, dtype=x.dtype)
        kl_block = 1
        while kl_block < N:
            kl_block *= 2
        _kl_div_loss_kernel[(1,)](silu, target, N, x.shape[0], loss, BLOCK=kl_block)
        return loss
