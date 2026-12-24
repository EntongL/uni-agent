import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_mse_kernel(
    x_ptr,
    target_ptr,
    out_ptr,
    sum_ptr,
    x_total,
    t_len,
    x_numel,
    BLOCK_X: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Program 0 reduces (sums) squared errors into sum_ptr.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    step = nprog * BLOCK_X

    if pid == 0:
        acc = tl.zeros((BLOCK_X,), dtype=tl.float32)
        for start in range(0, x_numel, BLOCK_X):
            n = start + tl.arange(0, BLOCK_X)
            mask = n < x_numel
            xv = tl.load(x_ptr + n, mask=mask, other=0.0).to(tl.float32)
            tv = tl.load(target_ptr + (n % t_len), mask=mask, other=0.0).to(tl.float32)
            d = xv - tv
            acc += d * d
        tl.store(sum_ptr, tl.sum(acc))
        return

    # Each other program handles a contiguous chunk of x for the is_in output.
    base = pid * BLOCK_X
    for start in range(base, x_total, step):
        n = start + tl.arange(0, BLOCK_X)
        mask = n < x_total
        xv = tl.load(x_ptr + n, mask=mask, other=0.0)
        # target broadcast to (BLOCK_X, BLOCK_T)
        tj = tl.arange(0, BLOCK_T)
        tmask = tj[None, :] < t_len
        tv = tl.load(target_ptr + tj[None, :], mask=tmask, other=float("-inf"))
        eq = (xv[:, None] == tv)
        found = tl.max(tl.where(tmask, eq, False), axis=1)
        tl.store(out_ptr + n, found.to(out_ptr.dtype.element_ty), mask=mask)


def _isin_mse(x, target):
    x = x.contiguous()
    target = target.contiguous()
    x_total = x.numel()
    t_len = target.numel()
    out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
    sum_ptr = torch.zeros(1, dtype=torch.float32, device=x.device)

    BLOCK_X = 256
    BLOCK_T = 128
    grid = (256,)
    _isin_mse_kernel[grid](
        x, target, out, sum_ptr, x_total, t_len, x_numel=x_total,
        BLOCK_X=BLOCK_X, BLOCK_T=BLOCK_T,
    )
    loss = sum_ptr / float(x_total)
    return out, loss


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, target):
        return _isin_mse(x, target)
