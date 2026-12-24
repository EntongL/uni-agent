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
    # KLDivLoss(reduction="batchmean") with log_target=False:
    #   loss = (1 / BATCH) * sum(target * (silu - log(silu)))
    # Clamp the log argument to a small positive floor so the result stays
    # finite (matching the framework's finite scalar output).
    FLOOR: tl.constexpr = 1e-38
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        s = tl.load(Silu + offs, mask=mask, other=1.0)
        t = tl.load(Target + offs, mask=mask, other=0.0)
        safe = tl.maximum(s, tl.full([BLOCK], FLOOR, dtype=tl.float32))
        total += tl.where(mask, t * (s - tl.log(safe)), 0.0)
    loss = tl.sum(total) / BATCH
    tl.store(OUT, loss)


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
        _kl_div_loss_kernel[(1,)](silu, target, N, x.shape[0], loss, BLOCK=BLOCK)
        return loss
