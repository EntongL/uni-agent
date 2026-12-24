import torch
import triton
import triton.language as tl


@triton.jit
def _equal_cat_kernel(x1_ptr, x2_ptr, equal_ptr, cat_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x1_ptr + offs, mask=mask, other=0.0)
    b = tl.load(x2_ptr + offs, mask=mask, other=0.0)
    # element-wise equal
    tl.store(cat_ptr + offs, a, mask=mask)
    tl.store(cat_ptr + n + offs, b, mask=mask)
    # all-equal flag
    neq = tl.sum(tl.where(a != b, 1, 0).to(tl.int32), axis=0)
    tl.store(equal_ptr, (neq == 0).to(tl.int8))


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        n = x1.numel()
        x1f = x1.reshape(-1).contiguous()
        x2f = x2.reshape(-1).contiguous()
        equal = torch.empty((), dtype=torch.bool, device=x1.device)
        cat = torch.empty(2 * n, dtype=x1.dtype, device=x1.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        _equal_cat_kernel[(1,)](
            x1f, x2f, equal, cat, n, BLOCK=BLOCK,
        )
        cat_result = cat.reshape(2 * n).view(x1.shape[0] * 2 if x1.dim() == 1 else x1.shape)
        return equal, cat_result
