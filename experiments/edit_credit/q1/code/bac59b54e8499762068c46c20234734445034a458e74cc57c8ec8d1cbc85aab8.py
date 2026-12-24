import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_flat(x_ptr, out_ptr,
                     base0, base1, base2, base3,
                     o0, o1, o2, o3,
                     clip,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = base0 * base1 * base2 * base3
    mask = offs < total

    # decode flat index into the (base0, base1, base2, base3) base coords
    d3 = offs % base3
    t2 = offs // base3
    d2 = t2 % base2
    t1 = t2 // base2
    d1 = t1 % base1
    d0 = t1 // base1

    xoff = d0 * o0 + d1 * o1 + d2 * o2 + d3 * o3
    v = tl.clamp(tl.load(x_ptr + xoff, mask=mask, other=0.0), -clip, clip)

    obase = d0 * base0 + d1 * base1 + d2 * base2 + d3 * base3
    tl.store(out_ptr + 0 * total + obase, v, mask=mask)
    tl.store(out_ptr + 1 * total + obase, v, mask=mask)
    tl.store(out_ptr + 2 * total + obase, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        ndim = x.dim()
        sd = self.stack_dimension
        if sd < 0:
            sd = ndim + sd

        base = list(x.shape)
        del base[sd]

        # pad base to 4 dims (prepend 1s)
        while len(base) < 4:
            base.insert(0, 1)
        b0, b1, b2, b3 = base
        total = b0 * b1 * b2 * b3

        out = torch.empty([3] + base, dtype=x.dtype, device=x.device)
        clip = self.clip_value
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        # output (base) strides, matching the out buffer layout
        o = out.stride()
        base0 = o[0]
        base1 = o[1]
        base2 = o[2]
        base3 = o[3]

        # source element strides, mapped from base coords back to x coords
        src = x.stride()
        src_idx = list(range(sd)) + list(range(sd + 1, ndim))
        o0 = src[src_idx[0]] if len(src_idx) > 0 else 0
        o1 = src[src_idx[1]] if len(src_idx) > 1 else 0
        o2 = src[src_idx[2]] if len(src_idx) > 2 else 0
        o3 = src[src_idx[3]] if len(src_idx) > 3 else 0

        _clip_stack_flat[grid](
            x, out,
            base0, base1, base2, base3,
            o0, o1, o2, o3,
            clip,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
