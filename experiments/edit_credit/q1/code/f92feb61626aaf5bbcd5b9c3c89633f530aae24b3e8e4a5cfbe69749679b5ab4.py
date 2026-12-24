import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    out_ptr,
    x_ptr,
    n_elements,
    dim,
    d0, d1, d2, d3, d4,
    clip_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    lo = -clip_value
    hi = clip_value
    xc = tl.where(x < lo, lo, x)
    xc = tl.where(xc > hi, hi, xc)

    # out = stack 3 copies of x along axis `dim`.
    # out flat index = r0*d1*d2*d3*d4 + r1*d2*d3*d4 + r2*d3*d4 + r3*d4 + r4,
    # where the "stacked" axis r_{dim} is the copy index in {0,1,2}.
    # base = out index with the stacked axis forced to 0.
    if dim == 0:
        r4 = offs % d4
        t4 = (offs - r4) // d4
        r3 = t4 % d3
        t3 = (offs - r4 - r3 * d4) // (d3 * d4)
        r2 = t3 % d2
        t2 = (offs - r4 - r3 * d4 - r2 * d3 * d4) // (d2 * d3 * d4)
        r1 = t2 % d1
        r0 = (offs - r4 - r3 * d4 - r2 * d3 * d4 - r1 * d2 * d3 * d4) // (d1 * d2 * d3 * d4)
        base = offs - r0 * (3 * d1 * d2 * d3 * d4)
        stride = d2 * d3 * d4
        tl.store(out_ptr + base, xc, mask=mask)
        tl.store(out_ptr + base + stride, xc, mask=mask)
        tl.store(out_ptr + base + 2 * stride, xc, mask=mask)
    elif dim == 1:
        r4 = offs % d4
        t4 = (offs - r4) // d4
        r3 = t4 % d3
        t3 = (offs - r4 - r3 * d4) // (d3 * d4)
        r2 = t3 % d2
        r1 = (offs - r4 - r3 * d4 - r2 * d3 * d4) // (d2 * d3 * d4)
        r0 = (offs - r4 - r3 * d4 - r2 * d3 * d4 - r1 * d2 * d3 * d4) // (d1 * d2 * d3 * d4)
        base = offs - r1 * (3 * d2 * d3 * d4)
        stride = d3 * d4
        tl.store(out_ptr + base, xc, mask=mask)
        tl.store(out_ptr + base + stride, xc, mask=mask)
        tl.store(out_ptr + base + 2 * stride, xc, mask=mask)
    elif dim == 2:
        r4 = offs % d4
        t4 = (offs - r4) // d4
        r3 = t4 % d3
        r2 = (offs - r4 - r3 * d4) // (d3 * d4)
        r1 = (offs - r4 - r3 * d4 - r2 * d3 * d4) // (d2 * d3 * d4)
        r0 = (offs - r4 - r3 * d4 - r2 * d3 * d4 - r1 * d2 * d3 * d4) // (d1 * d2 * d3 * d4)
        base = offs - r2 * (3 * d3 * d4)
        stride = d4
        tl.store(out_ptr + base, xc, mask=mask)
        tl.store(out_ptr + base + stride, xc, mask=mask)
        tl.store(out_ptr + base + 2 * stride, xc, mask=mask)
    else:
        r3 = offs % d3
        r2 = (offs - r3) // d3
        r1 = (offs - r3 - r2 * d3) // d2
        r0 = (offs - r3 - r2 * d3 - r1 * d2) // d1
        base = offs - r2 * (3 * d3)
        stride = d3
        tl.store(out_ptr + base, xc, mask=mask)
        tl.store(out_ptr + base + stride, xc, mask=mask)
        tl.store(out_ptr + base + 2 * stride, xc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        clip_value = float(self.clip_value)
        dim = int(self.stack_dimension)
        out = torch.empty((3,) + tuple(x.shape), dtype=x.dtype, device=x.device)
        if x.numel() == 0:
            return out
        s = list(x.shape)
        if len(s) > 4:
            # Defensive fallback for shapes the operator cannot produce here.
            return torch.stack(
                [torch.clip(x, min=-clip_value, max=clip_value)] * 3, dim=dim
            )
        d0 = s[0] if len(s) > 0 else 1
        d1 = s[1] if len(s) > 1 else 1
        d2 = s[2] if len(s) > 2 else 1
        d3 = s[3] if len(s) > 3 else 1
        d4 = s[4] if len(s) > 4 else 1

        n_elements = out.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clip_stack_kernel[grid](
            out, x, n_elements, dim, d0, d1, d2, d3, d4, clip_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
