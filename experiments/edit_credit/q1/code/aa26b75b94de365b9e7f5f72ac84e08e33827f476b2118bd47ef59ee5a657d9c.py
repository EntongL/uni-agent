import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kl_batchmean_kernel(x_ptr, target_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Single fused kernel: y = silu(x); loss = batchmean KLDivLoss(y, target)
    # per-element term: target * (log(target) - y);  loss = sum(terms) / batch_size
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = x * tl.sigmoid(x)
    t = tl.load(target_ptr + offs, mask=mask, other=0.0)
    # guard log(0): where t==0 the term t*log(t) is 0, so log value is irrelevant
    safe_t = tl.where(t > 0, t, 1.0)
    term = t * (tl.log(safe_t) - y)
    total = tl.sum(tl.where(mask, term, 0.0))
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        batch_size, num_classes = x.shape
        N = batch_size * num_classes

        loss = torch.empty((), device=x.device, dtype=x.dtype)
        _silu_kl_batchmean_kernel[(1,)](x, target, loss, N, BLOCK=1024)

        return loss / batch_size
