import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_logits_reduce_kernel(
    X, Y, OUT,
    N_ELEMENTS,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-program reduction computing mean BCE-with-logits loss, then logical_not."""
    base = tl.program_id(0)  # always 0, single program
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N_ELEMENTS

    # accumulate sum of per-element bce loss
    total = tl.zeros((), dtype=X.dtype.element_ty)
    count = 0

    for start in range(0, N_ELEMENTS, BLOCK_SIZE):
        cur = start + offs
        m = cur < N_ELEMENTS
        x = tl.load(X + cur, mask=m, other=0.0)
        t = tl.load(Y + cur, mask=m, other=0.0)
        # bce with logits element: max(x,0) - t*x + log(1+exp(-|x|))
        ax = tl.abs(x)
        # log(1 + exp(-ax)) computed stably
        log_term = tl.log(1.0 + tl.exp(-ax))
        el = tl.maximum(x, 0.0) - t * x + log_term
        total += tl.sum(tl.where(m, el, 0.0))
        count += tl.sum(tl.where(m, 1, 0).to(tl.int32))

    mean_loss = total / (N_ELEMENTS.to(X.dtype.element_ty))
    # logical_not: True where value == 0
    not_val = (mean_loss == 0.0).to(tl.int1)
    tl.store(OUT + base, not_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        x = logits.contiguous()
        y = targets.contiguous()
        N = x.numel()
        out = torch.empty((), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        _bce_logits_reduce_kernel[(1,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
