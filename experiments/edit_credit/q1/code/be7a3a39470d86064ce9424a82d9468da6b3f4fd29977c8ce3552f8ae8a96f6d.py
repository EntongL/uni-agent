import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _detach_isinf_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    """Elementwise isinf predicate computed entirely in-kernel.

    The reference performs ``x = torch.detach(x); x = torch.isinf(x)`` and returns
    a same-shape boolean tensor.  detach only cuts autograd, so the math reduces to
    a per-element predicate: True iff the element equals +inf or -inf (finite values
    and NaN are False).  We compare against both signed infinities directly rather
    than using |x|-overflow, because the runtime may dispatch a float64 kernel where
    the overflow sentinel does not equal inf.  Comparing against a finite value
    (or NaN) is False, so NaN never leaks through.
    """
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    valid = offs < numel
    val = tl.load(x_ptr + offs, mask=valid, other=0.0)
    is_pos_inf = val == float("inf")
    is_neg_inf = val == float("-inf")
    res = (is_pos_inf | is_neg_inf).to(tl.int1)
    tl.store(out_ptr + offs, res, mask=valid)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _detach_isinf_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
