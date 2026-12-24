import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Y, M, N, CLAMP_VAL, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = X + row * N + offs
    x = tl.load(ptr, mask=mask, other=0.0)
    x = tl.clamp(x, -CLAMP_VAL, CLAMP_VAL)
    x = x.to(tl.float32)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(Y + row * N + offs, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        ndim = x.dim()
        if self.softmax_dim < 0:
            d = (ndim + self.softmax_dim) % ndim
        else:
            d = self.softmax_dim

        if d != ndim - 1:
            perm = list(range(ndim))
            perm[d], perm[ndim - 1] = perm[ndim - 1], perm[d]
            x = x.permute(perm).contiguous()
            inverse = list(range(ndim))
            for i, p in enumerate(perm):
                inverse[p] = i
        else:
            inverse = None

        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(M,)](x, out, M, N, float(self.clamp_val), BLOCK_SIZE=BLOCK_SIZE)

        if inverse is not None:
            out = out.permute(inverse).contiguous()
        return out
