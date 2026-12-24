import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * tl.sigmoid(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _kl_batchmean_kernel(logit_ptr, target_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # logit_ptr holds silu(x) values; KLDivLoss(batchmean):
    # per element: target * (log(target) - logit)
    # loss = sum(all) / batch_size
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    t = tl.load(target_ptr + offs, mask=mask, other=0.0)
    l = tl.load(logit_ptr + offs, mask=mask, other=0.0)
    # guard log(0): where t==0 the term t*log(t) is 0, so log value is irrelevant
    safe_t = tl.where(t > 0, t, 1.0)
    term = t * (tl.log(safe_t) - l)
    total = tl.sum(term)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        batch_size, num_classes = x.shape
        N = batch_size * num_classes

        silu_out = torch.empty_like(x)
        _silu_kernel[(1,)](x, silu_out, N, BLOCK=1024)

        total = torch.empty((), device=x.device, dtype=x.dtype)
        _kl_batchmean_kernel[(1,)](silu_out, target, total, N, BLOCK=1024)

        loss = total / batch_size
        return loss
