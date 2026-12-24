import torch
import triton
import triton.language as tl


@triton.jit
def _cat_equal_kernel(x1, x2, out_cat, out_equal, n_elements, BLOCK: tl.constexpr):
    # Concatenate x1 and x2 along dim 0 (flattened), write to out_cat.
    # out_cat layout: [x1 (n), x2 (n)]
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset < n_elements
    x1_val = tl.load(x1 + offset, mask=mask, other=0.0)
    x2_val = tl.load(x2 + offset, mask=mask, other=0.0)
    # First half is x1, second half is x2
    tl.store(out_cat + offset, x1_val, mask=mask)
    tl.store(out_cat + n_elements + offset, x2_val, mask=mask)
    # Compute element-wise equality
    equal = (x1_val == x2_val).to(out_equal.dtype.element_ty)
    tl.store(out_equal + offset, equal, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        n = x1.numel()
        cat_result = torch.empty(2 * n, dtype=x1.dtype, device=x1.device)
        equal_result = torch.empty(n, dtype=torch.bool, device=x1.device)
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _cat_equal_kernel[grid](x1, x2, cat_result, equal_result, n, BLOCK=BLOCK)
        return equal_result, cat_result
