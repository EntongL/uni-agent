import torch
import triton
import triton.language as tl


@triton.jit
def _equal_cat_kernel(x1, x2, equal_out, cat_out, n1, n2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = n1 + n2

    # Equal: check if x1 == x2 element-wise in this chunk
    # equal_out is a single int32 scalar, initialized to 1
    # atomic_min will set it to 0 if any element differs
    eq_offs = pid * BLOCK + tl.arange(0, BLOCK)
    eq_mask = eq_offs < n1
    a = tl.load(x1 + eq_offs, mask=eq_mask, other=0)
    b = tl.load(x2 + eq_offs, mask=eq_mask, other=0)
    # 1 if all equal in this chunk, 0 if any mismatch
    chunk_eq = tl.min(tl.where(eq_mask, (a == b).to(equal_out.dtype.element_ty), 1))
    tl.atomic_min(equal_out, chunk_eq)

    # Cat: write x1 then x2 into cat_out
    cat_offs = pid * BLOCK + tl.arange(0, BLOCK)
    cat_mask = cat_offs < total
    from_x1 = cat_offs < n1
    ca = tl.load(x1 + cat_offs, mask=cat_mask & from_x1, other=0)
    cb = tl.load(x2 + (cat_offs - n1), mask=cat_mask & (~from_x1), other=0)
    tl.store(cat_out + cat_offs, tl.where(from_x1, ca, cb), mask=cat_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        n1 = x1.numel()
        n2 = x2.numel()
        n_total = n1 + n2
        BLOCK = 128
        n_chunks = triton.cdiv(n_total, BLOCK)
        # Use int32 for atomic_min; convert to bool view for return
        equal_int = torch.ones((), dtype=torch.int32, device=x1.device)
        cat_result = torch.empty((n_total,), dtype=x1.dtype, device=x1.device)
        grid = (n_chunks,)
        _equal_cat_kernel[grid](x1, x2, equal_int, cat_result, n1, n2, BLOCK=BLOCK)
        # Return as bool scalar to match reference
        equal_result = equal_int != 0
        return equal_result, cat_result
