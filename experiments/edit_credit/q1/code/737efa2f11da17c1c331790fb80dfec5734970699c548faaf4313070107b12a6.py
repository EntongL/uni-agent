import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_isinf_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    # Load the full row (N <= BLOCK_N) in one shot.
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=1.0)

    inf = tl.full([BLOCK_N], float('inf'), dtype=tl.float32)
    pos_inf = tl.sum(tl.where(vals == inf, 1, 0).to(tl.int32))
    neg_inf = tl.sum(tl.where(vals == -inf, 1, 0).to(tl.int32))

    # Product is infinite if any factor is infinite (and no zero cancels it).
    has_zero = tl.sum(tl.where(vals == 0.0, 1, 0).to(tl.int32))
    any_inf = (pos_inf + neg_inf) > 0
    # inf * 0 is nan in torch, not inf; treat nan as not inf.
    inf_result = any_inf & (has_zero == 0)

    # Overflow to inf from finite factors: magnitude via log-sum.
    abs_vals = tl.abs(vals)
    safe = tl.where(abs_vals == 0.0, 1.0, abs_vals)
    log_sum = tl.sum(tl.log(safe))
    # float32 max ~ exp(88.7)
    overflow = log_sum > 88.7
    result = inf_result | overflow
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty((rows,), dtype=torch.bool, device=x.device)
        BLOCK_N = 512
        grid = (rows,)
        _prod_isinf_kernel[grid](x, out, cols, BLOCK_N=BLOCK_N)
        return out
