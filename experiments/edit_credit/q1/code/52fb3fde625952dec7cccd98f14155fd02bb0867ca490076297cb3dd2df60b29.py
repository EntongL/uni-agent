import torch
import triton
import triton.language as tl


@triton.jit
def _cat_kernel(x1_ptr, x2_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x1_ptr + offs, mask=mask)
    b = tl.load(x2_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, a, mask=mask)
    tl.store(out_ptr + n + offs, b, mask=mask)


@triton.jit
def _equal_kernel(x1_ptr, x2_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x1_ptr + offs, mask=mask, other=0.0)
    b = tl.load(x2_ptr + offs, mask=mask, other=0.0)
    eq = (a == b)
    tl.store(out_ptr + pid, tl.min(tl.where(mask, eq, 1), 0), )


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        n = x1.numel()
        out = torch.empty(2 * n, dtype=x1.dtype, device=x1.device)
        BLOCK = 128
        grid_cat = (triton.cdiv(n, BLOCK),)
        _cat_kernel[grid_cat](x1, x2, out, n, BLOCK=BLOCK)

        # equal: all elements equal -> single bool
        eq_out = torch.ones(1, dtype=torch.bool, device=x1.device)
        # use a scalar accumulation kernel
        _equal_scalar_kernel[(1,)](x1, x2, eq_out, n, BLOCK=BLOCK)
        equal_result = bool(eq_out.item())
        return equal_result, out


@triton.jit
def _equal_scalar_kernel(x1_ptr, x2_ptr, out_ptr, n, BLOCK: tl.constexpr):
    acc = tl.zeros((), dtype=tl.int32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(x1_ptr + offs, mask=mask, other=0.0)
        b = tl.load(x2_ptr + offs, mask=mask, other=0.0)
        eq = tl.where(mask, (a == b).to(tl.int32), 1)
        acc += tl.min(eq, 0)
    tl.store(out_ptr, (acc == 1).to(tl.int32))
