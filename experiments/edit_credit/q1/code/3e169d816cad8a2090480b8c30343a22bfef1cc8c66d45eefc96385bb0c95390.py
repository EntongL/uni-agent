import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    dim,
    d0, d1, d2,
    clip_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask)
    xc = tl.clamp(x, -clip_value, clip_value)

    if dim == 0:
        # out shape (3, d0, d1, d2); input index = r1*d1*d2 + r2*d2 + r3
        r1 = offs % d2
        t1 = (offs - r1) // d2
        r2 = t1 % d1
        r3 = (offs - r2) // d1
        in_idx = r3 * (d1 * d2) + r2 * d2 + r1
        base = offs - r3 * (3 * d1 * d2)
        tl.store(out_ptr + base, xc, mask=mask)
        tl.store(out_ptr + base + d1 * d2, xc, mask=mask)
        tl.store(out_ptr + base + 2 * d1 * d2, xc, mask=mask)
    elif dim == 1:
        # out shape (d0, 3, d1, d2); input index = r0*d1*d2 + r2*d2 + r3
        r3 = offs % d2
        t3 = (offs - r3) // d2
        r2 = t3 % d1
        r0 = (offs - r3 - r2 * d2) // (d1 * d2)
        in_idx = r0 * (d1 * d2) + r2 * d2 + r3
        base = offs - r2 * (3 * d2)
        tl.store(out_ptr + base, xc, mask=mask)
        tl.store(out_ptr + base + d2, xc, mask=mask)
        tl.store(out_ptr + base + 2 * d2, xc, mask=mask)
    else:
        # out shape (d0, d1, 3, d2); input index = r0*d1*d2 + r1*d2 + r3
        r3 = offs % d2
        r1 = (offs - r3) // d2
        r0 = (offs - r3 - r1 * d2) // (d1 * d2)
        in_idx = r0 * (d1 * d2) + r1 * d2 + r3
        base = offs - r1 * (3 * d2)
        tl.store(out_ptr + base, xc, mask=mask)
        tl.store(out_ptr + base + d2, xc, mask=mask)
        tl.store(out_ptr + base + 2 * d2, xc, mask=mask)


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
        ndim = x.dim()
        if ndim == 2:
            d0, d1, d2 = x.shape[0], x.shape[1], 1
        elif ndim == 3:
            d0, d1, d2 = x.shape
        else:
            return torch.stack([torch.clip(x, min=-clip_value, max=clip_value)] * 3, dim=dim)

        n_elements = out.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clip_stack_kernel[grid](
            x, out, n_elements, dim, d0, d1, d2, clip_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
