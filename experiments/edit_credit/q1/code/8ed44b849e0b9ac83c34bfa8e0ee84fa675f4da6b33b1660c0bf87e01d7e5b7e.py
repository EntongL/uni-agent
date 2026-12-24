import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(
    x_ptr,
    out_ptr,
    n0, n1, n2,
    dim,
    mask_value,
    BLOCK: tl.constexpr,
):
    # Output is x with `dim` (size 1) squeezed out.
    # Compute output element count.
    if dim == 0:
        total = n1 * n2
    elif dim == 1:
        total = n0 * n2
    else:
        total = n0 * n1

    for base in range(tl.program_id(0) * BLOCK, total, 256 * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        m = offs < total
        if dim == 0:
            o1 = offs // n2
            o2 = offs % n2
            i0 = 0
            i1 = o1
            i2 = o2
        elif dim == 1:
            o0 = offs // n2
            o2 = offs % n2
            i0 = o0
            i1 = 0
            i2 = o2
        else:
            o0 = offs // n1
            o1 = offs % n1
            i0 = o0
            i1 = o1
            i2 = 0
        idx = i0 * (n1 * n2) + i1 * n2 + i2
        val = tl.load(x_ptr + idx, mask=m, other=0.0)
        result = tl.where(val == mask_value, 0.0, val)
        tl.store(out_ptr + offs, result, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        in_shape = list(x.shape)
        out_shape = list(x.shape)
        out_shape.pop(self.dim)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        _squeeze_eq_masked_fill_kernel[(256,)](
            x, out,
            in_shape[0], in_shape[1], in_shape[2],
            self.dim,
            self.mask_value,
            BLOCK=1024,
            num_warps=4,
        )
        return out
