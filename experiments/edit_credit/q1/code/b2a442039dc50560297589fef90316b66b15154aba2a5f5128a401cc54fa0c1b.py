import torch
import triton
import triton.language as tl


@triton.jit
def _stack_pow_kernel(x_ptr, y_ptr, out_ptr,
                      N,
                      dim,
                      S0, S1, S2, S3,
                      O0, O1, O2, O3,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # output linear index -> (i0, i1, i2, i3)
    i3 = offs % O3
    t2 = offs // O3
    i2 = t2 % O2
    t1 = t2 // O2
    i1 = t1 % O1
    i0 = t1 // O1

    # source index: keep all dims; the stacked dim (== dim) is 0 for both x and y
    # (its stride is zeroed in the host-built S array)
    sx = i0 * S0 + i1 * S1 + i2 * S2 + i3 * S3

    x_val = tl.load(x_ptr + sx, mask=mask)
    y_val = tl.load(y_ptr + sx, mask=mask)

    val = x_val * x_val
    val = tl.where(i1 == 1, y_val * y_val, val)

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

        xs = list(x.stride())
        os_ = list(out.stride())

        # source strides (ndim dims), zero out the stacked dim, pad to 4
        S = [0 if d == dim else s for d, s in enumerate(xs)]
        while len(S) < 4:
            S.append(0)
        S0, S1, S2, S3 = S[0], S[1], S[2], S[3]

        # output strides (ndim+1 dims), pad to 4
        O = list(os_)
        while len(O) < 4:
            O.append(1)
        O0, O1, O2, O3 = O[0], O[1], O[2], O[3]

        N = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _stack_pow_kernel[grid](x, y, out, N, dim,
                                S0, S1, S2, S3,
                                O0, O1, O2, O3,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
