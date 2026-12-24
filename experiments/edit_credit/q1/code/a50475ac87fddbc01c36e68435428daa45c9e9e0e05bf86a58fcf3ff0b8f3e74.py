import torch
import triton
import triton.language as tl


@triton.jit
def _cat_kernel(x1, x2, out_cat, n_elements, BLOCK: tl.constexpr):
    # Concatenate x1 and x2 along dim 0 (flattened), write to out_cat.
    # out_cat layout: [x1 (n), x2 (n)]
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset < n_elements
    x1_val = tl.load(x1 + offset, mask=mask, other=0.0)
    x2_val = tl.load(x2 + offset, mask=mask, other=0.0)
    tl.store(out_cat + offset, x1_val, mask=mask)
    tl.store(out_cat + n_elements + offset, x2_val, mask=mask)


@triton.jit
def _equal_kernel(x1, x2, out_equal, n_elements, BLOCK: tl.constexpr):
    # Compute whether x1 and x2 are element-wise equal.
    # Writes 1 if all equal, 0 if any differ.
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset < n_elements
    x1_val = tl.load(x1 + offset, mask=mask, other=0.0)
    x2_val = tl.load(x2 + offset, mask=mask, other=0.0)
    not_equal = (x1_val != x2_val).to(out_equal.dtype.element_ty)
    tl.atomic_max(out_equal, not_equal)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        n = x1.numel()
        cat_result = torch.empty(2 * n, dtype=x1.dtype, device=x1.device)
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _cat_kernel[grid](x1, x2, cat_result, n, BLOCK=BLOCK)
        # Compute equal using triton kernel
        any_diff = torch.zeros(1, dtype=torch.int32, device=x1.device)
        _equal_kernel[grid](x1, x2, any_diff, n, BLOCK=BLOCK)
        equal_result = any_diff.item() == 0
        return equal_result, cat_result
