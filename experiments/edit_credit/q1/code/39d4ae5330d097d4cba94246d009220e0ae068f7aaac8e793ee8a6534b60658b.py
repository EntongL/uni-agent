import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, M, N, BLOCK_N: tl.constexpr):
    # 2D input of shape (M, N); softmax along dim 1 (the N axis).
    row = tl.program_id(0)
    base = X + row * N
    out = Y + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))

    xmax = tl.max(x, axis=0)
    # -inf - (-inf) is NaN; guard the all-masked / all -inf case.
    xmax = tl.where(tl.isinf(xmax) & (xmax < 0), 0.0, xmax)

    e = tl.exp(x - xmax)
    s = tl.sum(e, axis=0)
    s = tl.where(s == 0.0, 1.0, s)
    y = e / s

    tl.store(out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = torch.clone(x)
        x = x.contiguous()
        dim = self.input_shape

        if x.dim() == 2:
            M, N = x.shape
            out = torch.empty_like(x)
            BLOCK_N = triton.next_power_of_2(N)
            _softmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
            return out

        # General path: reduce over `dim`, flatten the rest.
        ndim = x.dim()
        if dim < 0:
            dim = ndim + dim
        lead = x.shape[:dim]
        red = x.shape[dim]
        trail = x.shape[dim + 1:]

        x2d = x.reshape(-1, red)
        out = torch.empty_like(x2d)
        M2 = x2d.shape[0]
        BLOCK_N = triton.next_power_of_2(red)
        _softmax_kernel[(M2,)](x2d, out, M2, red, BLOCK_N=BLOCK_N)
        return out.reshape(lead + (red,) + trail)
