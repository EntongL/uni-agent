import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_1d(x_ptr, out_ptr, total, clip, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    v = tl.clamp(tl.load(x_ptr + offs, mask=mask, other=0.0), -clip, clip)
    tl.store(out_ptr + 0 * total + offs, v, mask=mask)
    tl.store(out_ptr + 1 * total + offs, v, mask=mask)
    tl.store(out_ptr + 2 * total + offs, v, mask=mask)


@triton.jit
def _clip_stack_2d(x_ptr, out_ptr, R, C, x_rs, x_cs, o_rs, o_cs, clip,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < R * C
    r = offs // C
    c = offs % C
    v = tl.clamp(tl.load(x_ptr + r * x_rs + c * x_cs, mask=mask, other=0.0),
                 -clip, clip)
    tl.store(out_ptr + r * o_rs + c * o_cs + 0 * C, v, mask=mask)
    tl.store(out_ptr + r * o_rs + c * o_cs + 1 * C, v, mask=mask)
    tl.store(out_ptr + r * o_rs + c * o_cs + 2 * C, v, mask=mask)


@triton.jit
def _clip_stack_3d(x_ptr, out_ptr, R, C, D,
                   x_rs, x_cs, x_ds,
                   o_rs, o_cs, o_ds, clip,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < R * C * D
    r = offs // (C * D)
    rem = offs % (C * D)
    c = rem // D
    d = rem % D
    v = tl.clamp(tl.load(x_ptr + r * x_rs + c * x_cs + d * x_ds, mask=mask,
                         other=0.0), -clip, clip)
    tl.store(out_ptr + r * o_rs + c * o_cs + d * o_ds + 0 * C * D, v, mask=mask)
    tl.store(out_ptr + r * o_rs + c * o_cs + d * o_ds + 1 * C * D, v, mask=mask)
    tl.store(out_ptr + r * o_rs + c * o_cs + d * o_ds + 2 * C * D, v, mask=mask)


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

        out = torch.empty([3] + base, dtype=x.dtype, device=x.device)
        clip = self.clip_value
        BLOCK_SIZE = 1024

        n = len(base)
        if n == 1:
            total = base[0]
            _clip_stack_1d[(triton.cdiv(total, BLOCK_SIZE),)](
                x, out, total, clip, BLOCK_SIZE=BLOCK_SIZE)
        elif n == 2:
            R, C = base
            _clip_stack_2d[(triton.cdiv(R * C, BLOCK_SIZE),)](
                x, out, R, C,
                x.stride(0), x.stride(1),
                out.stride(1), out.stride(2), clip,
                BLOCK_SIZE=BLOCK_SIZE)
        elif n == 3:
            R, C, D = base
            _clip_stack_3d[(triton.cdiv(R * C * D, BLOCK_SIZE),)](
                x, out, R, C, D,
                x.stride(0), x.stride(1), x.stride(2),
                out.stride(1), out.stride(2), out.stride(3), clip,
                BLOCK_SIZE=BLOCK_SIZE)
        else:
            # general fallback: flatten both views
            total = 1
            for s in base:
                total *= s
            xf = x.contiguous().reshape(total)
            of = out.reshape(3, total)
            _clip_stack_1d[(triton.cdiv(total, BLOCK_SIZE),)](
                xf, of, total, clip, BLOCK_SIZE=BLOCK_SIZE)
        return out
