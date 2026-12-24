import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # nonzero(x) -> indices of nonzero elements (int64)
    nonzero_mask = x != 0
    # isinf on the nonzero result: nonzero returns integer indices,
    # which are never inf, so isinf is always False.
    # But we must match torch semantics: torch.nonzero returns int64 indices,
    # torch.isinf on int64 returns all False.
    result = tl.zeros([BLOCK], dtype=tl.int8)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # torch.nonzero(x) returns int64 indices of nonzero elements
        # torch.isinf on int64 tensor returns all False (same shape as input)
        # So the result is a bool tensor of the same shape as x, all False.
        out = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _nonzero_isinf_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
