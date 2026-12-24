import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cosine_kernel(X, Y, Out,
                         clamp_min, clamp_max,
                         R, eps,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < R

    x = tl.load(X + row * R + offs, mask=mask, other=0.0)
    y = tl.load(Y + row * R + offs, mask=mask, other=0.0)

    x = tl.maximum(x, clamp_min)
    x = tl.minimum(x, clamp_max)

    dot = tl.sum(x * y)
    norm_x = tl.sqrt(tl.sum(x * x))
    norm_y = tl.sqrt(tl.sum(y * y))

    denom = norm_x * norm_y
    denom = tl.maximum(denom, eps)
    sim = dot / denom

    tl.store(Out + row, sim)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, similarity_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.similarity_dim = similarity_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        shape = list(x.shape)
        ndim = len(shape)

        if self.similarity_dim < 0:
            d = self.similarity_dim + ndim
        else:
            d = self.similarity_dim

        # Reduce over the whole similarity axis; result keeps the other dims.
        outer = 1
        for i in range(d):
            outer *= shape[i]
        R = 1
        for i in range(d, ndim):
            R *= shape[i]

        x2 = x.view(outer, R)
        y2 = y.view(outer, R)

        out = torch.empty((outer,), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(R)
        eps = 1e-8
        _clamp_cosine_kernel[(outer,)](
            x2, y2, out,
            self.clamp_min, self.clamp_max,
            R, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        out_shape = shape[:d] + shape[d + 1:]
        return out.view(out_shape)
