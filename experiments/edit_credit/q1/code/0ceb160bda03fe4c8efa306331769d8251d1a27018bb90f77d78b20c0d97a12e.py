import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(
    x_ptr, out_ptr,
    mask_value,
    dim,
    n0, n1, n2, n3,
    squeeze,
    BLOCK: tl.constexpr,
):
    # output shape after squeeze:
    #   dim=0: (n1, n2, n3)
    #   dim=1: (n0, n2, n3)
    if squeeze:
        total = n1 * n2 * n3
    else:
        total = n0 * n2 * n3

    pid = tl.program_id(0)
    num = tl.num_programs(0)

    for base in range(pid * BLOCK, total, num * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total

        # output index -> input index
        o2 = idx % n3
        tmp = idx // n3
        o1 = tmp % n2
        o0 = tmp // n2

        if squeeze:
            i0 = o0
            i1 = o1
            i2 = o2
        else:
            i0 = o0
            i1 = 0
            i2 = o1
            # for dim=1: out (n0,n2,n3); i2 is o1 (the n2 axis)
        # recompute for dim=1 case properly below
        if dim == 1:
            # out (n0, n2, n3)
            i0 = o0
            i1 = 0
            i2 = o1  # o1 is n2 axis
        elif dim == 0:
            i0 = 0
            i1 = o0
            i2 = o1
        else:
            i0 = o0
            i1 = o1
            i2 = o2

        in_idx = ((i0 * n1) + i1) * n2 * n3 + i2 * n3 + o2
        x = tl.load(x_ptr + in_idx, mask=mask, other=0.0)
        eq = (x == mask_value)
        out = tl.where(eq, 0.0, x)
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        shape = x.shape
        if len(shape) == 4:
            n0, n1, n2, n3 = shape
            squeeze = (shape[self.dim] == 1)
            if self.dim == 1:
                out_shape = (n0, n2, n3)
            elif self.dim == 0:
                out_shape = (n1, n2, n3)
            else:
                out_shape = (n0, n1, n3)
        else:
            # fallback: generic
            out_shape = tuple(s for i, s in enumerate(shape) if i != self.dim)
            n0, n1, n2, n3 = shape
            squeeze = (shape[self.dim] == 1)

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        if len(out_shape) == 3:
            m0, m1, m2 = out_shape
            total = m0 * m1 * m2
        elif len(out_shape) == 2:
            m0, m1 = out_shape
            m2 = 1
            total = m0 * m1
        else:
            m0 = total = out_shape[0]
            m1 = m2 = 1

        BLOCK = 1024
        grid = (256,)
        _squeeze_eq_masked_fill_kernel[grid](
            x, out,
            self.mask_value,
            self.dim,
            n0, n1, m1, m2,
            squeeze,
            BLOCK=BLOCK,
        )
        return out
