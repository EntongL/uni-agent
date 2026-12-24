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
def _kl_div_loss_kernel(Silu, Target, N, BATCH, OUT):
    # total = sum over all elements of target * (silu - log(silu))
    # loss = total / BATCH  (batchmean)
    offs = tl.arange(0, N)
    s = tl.load(Silu + offs)
    t = tl.load(Target + offs)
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
        _kl_div_loss_kernel[(1,)](silu, target, N, x.shape[0], loss)
        return loss
