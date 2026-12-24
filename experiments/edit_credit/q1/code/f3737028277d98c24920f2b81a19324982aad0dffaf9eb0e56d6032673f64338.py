import torch
import triton
import triton.language as tl


@triton.jit
def _stack_pow_kernel(x_ptr, y_ptr, out_ptr,
                      N,
                      dim,
                      OS0, OS1, OS2, OS3,
                      OS4, OS5, OS6, OS7,
                      SS0, SS1, SS2, SS3,
                      SS4, SS5, SS6, SS7,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Decompose the flat output index into coordinates along each of the
    # (ndim+1) output axes.  The stacked axis (== dim) is the one whose
    # coordinate selects between x (coord 0) and y (coord 1).
    r = offs
    c0 = r % OS0
    r = r // OS0
    c1 = r % OS1
    r = r // OS1
    c2 = r % OS2
    r = r // OS2
    c3 = r % OS3
    r = r // OS3
    c4 = r % OS4
    r = r // OS4
    c5 = r % OS5
    r = r // OS5
    c6 = r % OS6
    r = r // OS6
    c7 = r % OS7

    # Source index: for each output axis, if it is the stacked axis it
    # contributes nothing to the source offset; otherwise it maps to the
    # corresponding source axis (skipping the stacked axis).
    sx = tl.zeros_like(offs)
    sx = tl.where(c0 == 0, sx, c0 * SS0)
    sx = tl.where(c1 == 0, sx, c1 * SS1)
    sx = tl.where(c2 == 0, sx, c2 * SS2)
    sx = tl.where(c3 == 0, sx, c3 * SS3)
    sx = tl.where(c4 == 0, sx, c4 * SS4)
    sx = tl.where(c5 == 0, sx, c5 * SS5)
    sx = tl.where(c6 == 0, sx, c6 * SS6)
    sx = tl.where(c7 == 0, sx, c7 * SS7)

    # Stacked coordinate: the coordinate of the axis equal to `dim`.
    sc = tl.where(dim == 0, c0,
          tl.where(dim == 1, c1,
          tl.where(dim == 2, c2,
          tl.where(dim == 3, c3,
          tl.where(dim == 4, c4,
          tl.where(dim == 5, c5,
          tl.where(dim == 6, c6, c7)))))))

    x_val = tl.load(x_ptr + sx, mask=mask)
    y_val = tl.load(y_ptr + sx, mask=mask)
    val = tl.where(sc == 1, y_val, x_val)
    val = val * val

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        dim = self.dim
        x = x.contiguous()
        y = y.contiguous()
        ndim = x.dim()
        shape = list(x.shape)
        shape.insert(dim, 2)
        out = torch.empty(shape, dtype=x.dtype, device=x.device)

        # Output strides, one per output axis (ndim+1), padded to 8.
        OS = list(out.stride())
        while len(OS) < 8:
            OS.append(1)

        # Source strides, one per source axis (ndim), padded to 8.
        SS = list(x.stride())
        while len(SS) < 8:
            SS.append(1)

        N = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _stack_pow_kernel[grid](x, y, out, N, dim,
                                OS[0], OS[1], OS[2], OS[3],
                                OS[4], OS[5], OS[6], OS[7],
                                SS[0], SS[1], SS[2], SS[3],
                                SS[4], SS[5], SS[6], SS[7],
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
