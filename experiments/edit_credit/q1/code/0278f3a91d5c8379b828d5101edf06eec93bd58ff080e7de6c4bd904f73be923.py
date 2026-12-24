import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(
    x_ptr,
    out_ptr,
    n0, n1, n2,
    mask_value,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # out has the same shape as x; only the (size-1) squeezed dim is zeroed.
    total = n0 * n1 * n2

    for base in range(tl.program_id(0) * BLOCK, total, 256 * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        m = offs < total
        i2 = offs % n2
        i1 = (offs // n2) % n1
        i0 = offs // (n1 * n2)
        if DIM == 0:
            is_squeeze = (i0 == 0)
        elif DIM == 1:
            is_squeeze = (i1 == 0)
        else:
            is_squeeze = (i2 == 0)
        val = tl.load(x_ptr + offs, mask=m, other=0.0)
        result = tl.where(is_squeeze & (val == mask_value), 0.0, val)
        tl.store(out_ptr + offs, result, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        n0, n1, n2 = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty_like(x)
        _squeeze_eq_masked_fill_kernel[(256,)](
            x, out,
            n0, n1, n2,
            self.mask_value,
            DIM=self.dim,
            BLOCK=1024,
            num_warps=4,
        )
        return out
