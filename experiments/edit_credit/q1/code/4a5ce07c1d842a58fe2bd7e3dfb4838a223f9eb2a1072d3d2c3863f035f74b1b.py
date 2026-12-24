import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bcelogits_scalar_kernel(Xp, Yp, Op, n_elements, BLOCK_SIZE: tl.constexpr):
    # single-program fused reduction of BCEWithLogitsLoss(mean) then logical_not -> bool scalar
    start = tl.program_id(0) * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(Xp + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(Yp + offs, mask=mask, other=0.0).to(tl.float32)
    # binary cross entropy with logits elementwise:
    # max(z,0) - z*y + log(1 + exp(-|z|))
    ax = tl.abs(x)
    log_term = tl.where(ax > 20.0, -ax, tl.log(1.0 + tl.exp(-ax)))
    main = tl.maximum(x, 0.0) - x * y
    per = main + log_term
    s = tl.sum(tl.where(mask, per, 0.0), 0)
    mean_loss = s / n_elements
    # logical_not on float scalar: True iff value == 0
    notv = (mean_loss == 0.0)
    tl.store(Op, notv)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        x = logits.contiguous()
        y = targets.contiguous()
        nelem = x.numel()
        out_bool = torch.empty((), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 1024
        _bcelogits_scalar_kernel[(1,)](x, y, out_bool, nelem, BLOCK_SIZE=BLOCK_SIZE)
        return out_bool
