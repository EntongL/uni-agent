import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _detach_softplus_kernel(X, OUT, total_elems,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    idx = tl.arange(0, BLOCK_SIZE)
    offset = base + idx
    mask = offset < total_elems
    x_vals = tl.load(X + offset, mask=mask, other=float('-inf'))
    # Compute numerically stable softplus: ln(1 + exp(x))
    # For x > 0: x + ln(1 + exp(-x))
    # For x <= 0: ln(1 + exp(x))
    pos_mask = x_vals > 0
    neg_exp = tl.exp(tl.where(pos_mask, -x_vals, x_vals))
    log_term = tl.log(1.0 + neg_exp)
    result = tl.where(pos_mask, x_vals + log_term, log_term)
    tl.store(OUT + offset, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.detach().reshape(-1)
        total = x_flat.numel()
        out_flat = torch.empty_like(x_flat)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _detach_softplus_kernel[grid](x_flat, out_flat, total,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out_flat.reshape(orig_shape)
