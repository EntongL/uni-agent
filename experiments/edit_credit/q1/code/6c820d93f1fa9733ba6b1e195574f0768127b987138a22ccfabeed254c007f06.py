import torch
import triton
import triton.language as tl


@triton.jit
def _cat_equal_kernel(x1_ptr, x2_ptr, out_ptr, eq_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x1_ptr + offs, mask=mask, other=0.0)
    b = tl.load(x2_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, a, mask=mask)
    tl.store(out_ptr + n + offs, b, mask=mask)
    # reduce equality across the whole tensor via atomic into eq_ptr
    eq = tl.where(mask, (a == b).to(tl.int32), 1)
    tl.atomic_min(eq_ptr, tl.min(eq, 0))


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        n = x1.numel()
        out = torch.empty(2 * n, dtype=x1.dtype, device=x1.device)
        eq_out = torch.ones(1, dtype=torch.int32, device=x1.device)
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _cat_equal_kernel[grid](x1, x2, out, eq_out, n, BLOCK=BLOCK)
        equal_result = bool(eq_out[0].item())
        return equal_result, out
