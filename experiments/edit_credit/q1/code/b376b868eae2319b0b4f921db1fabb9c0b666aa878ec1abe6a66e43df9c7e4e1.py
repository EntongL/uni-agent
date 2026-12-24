import torch
import triton
import triton.language as tl


@triton.jit
def _stack_pow_kernel(x_ptr, y_ptr, out_ptr,
                      N,
                      dim: tl.constexpr,
                      # output shape per axis (ndim+1), padded to 8 with 1
                      D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr,
                      D3: tl.constexpr, D4: tl.constexpr, D5: tl.constexpr,
                      D6: tl.constexpr, D7: tl.constexpr,
                      # source strides per source axis (ndim), padded to 8 with 0
                      SS0: tl.constexpr, SS1: tl.constexpr, SS2: tl.constexpr,
                      SS3: tl.constexpr, SS4: tl.constexpr, SS5: tl.constexpr,
                      SS6: tl.constexpr, SS7: tl.constexpr,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Decompose the flat output index into coordinates along each of the
    # (ndim+1) output axes using the output shape (row-major).
    r = offs
    c0 = r % D0
    r = r // D0
    c1 = r % D1
    r = r // D1
    c2 = r % D2
    r = r // D2
    c3 = r % D3
    r = r // D3
    c4 = r % D4
    r = r // D4
    c5 = r % D5
    r = r // D5
    c6 = r % D6
    r = r // D6
    c7 = r % D7

    # Source index: for each output axis, if it is the stacked axis it
    # contributes nothing (its source stride is 0); otherwise it maps to the
    # corresponding source axis (skipping the stacked axis).
    sx = tl.zeros_like(offs)
    sx = sx + c0 * SS0
    sx = sx + c1 * SS1
    sx = sx + c2 * SS2
    sx = sx + c3 * SS3
    sx = sx + c4 * SS4
    sx = sx + c5 * SS5
    sx = sx + c6 * SS6
    sx = sx + c7 * SS7

    # Stacked coordinate: the coordinate of the axis equal to `dim`.
    if dim == 0:
        sc = c0
    elif dim == 1:
        sc = c1
    elif dim == 2:
        sc = c2
    elif dim == 3:
        sc = c3
    elif dim == 4:
        sc = c4
    elif dim == 5:
        sc = c5
    elif dim == 6:
        sc = c6
    else:
        sc = c7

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

        # Output shape per axis (ndim+1), padded to 8 with 1.
        D = list(shape)
        while len(D) < 8:
            D.append(1)

        # Source strides per source axis (ndim), with 0 at the stacked axis
        # position so that axis contributes nothing to the source offset.
        # Padded to 8 with 0.
        SS = [0 if d == dim else s for d, s in enumerate(x.stride())]
        while len(SS) < 8:
            SS.append(0)

        N = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _stack_pow_kernel[grid](x, y, out, N,
                                dim=dim,
                                D0=D[0], D1=D[1], D2=D[2], D3=D[3],
                                D4=D[4], D5=D[5], D6=D[6], D7=D[7],
                                SS0=SS[0], SS1=SS[1], SS2=SS[2], SS3=SS[3],
                                SS4=SS[4], SS5=SS[5], SS6=SS[6], SS7=SS[7],
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
