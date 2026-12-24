import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cosine_kernel(X, Y, Out,
                         clamp_min, clamp_max,
                         N, eps,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + base + offs, mask=mask, other=0.0)
    y = tl.load(Y + base + offs, mask=mask, other=0.0)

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
        shape = x.shape
        if self.similarity_dim < 0:
            d = self.similarity_dim + len(shape)
        else:
            d = self.similarity_dim

        outer = 1
        for i in range(d):
            outer *= shape[i]
        n = 1
        for i in range(d + 1, len(shape)):
            n *= shape[i]

        x2 = x.view(outer, n)
        y2 = y.view(outer, n)

        out = torch.empty((outer,), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(n)
        eps = 1e-8
        _clamp_cosine_kernel[(outer,)](
            x2, y2, out,
            self.clamp_min, self.clamp_max,
            n, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out.view(shape[:d])
