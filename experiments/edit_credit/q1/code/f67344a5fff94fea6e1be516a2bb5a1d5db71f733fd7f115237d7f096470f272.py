import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(0, M, nprog):
        row = base + pid
        if row < M:
            offs = tl.arange(0, BLOCK_N)
            mask = offs < N
            x = tl.load(X + row * N + offs, mask=mask, other=-float('inf'))
            xmax = tl.max(x, axis=0)
            e = tl.exp(x - xmax)
            s = tl.sum(e, axis=0)
            y = e / s
            tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        dim = self.input_shape
        ndim = x.dim()
        if dim < 0:
            dim += ndim
        N = x.size(dim)
        shape = list(x.shape)
        M = math.prod(shape[:dim]) * math.prod(shape[dim + 1:])
        BLOCK_N = triton.next_power_of_2(N)

        # Move the softmax axis to the last position (no-op when it is already last).
        perm = list(range(ndim))
        perm[dim], perm[ndim - 1] = perm[ndim - 1], perm[dim]
        x2d = x.permute(perm).contiguous().view(M, N)

        out = torch.empty_like(x2d)
        _softmax_kernel[(256,)](x2d, out, M, N, BLOCK_N=BLOCK_N)

        # Undo the axis move to restore the original layout.
        out_nd = out.view(x2d.shape).permute(perm).contiguous()
        return out_nd
