import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cosine_kernel(
    X, Y, Out,
    M, N,
    CLAMP_MIN, CLAMP_MAX,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N + offs
    x = tl.load(X + base, mask=mask, other=0.0)
    y = tl.load(Y + base, mask=mask, other=0.0)
    x = tl.clamp(x, CLAMP_MIN, CLAMP_MAX)
    dot_xy = tl.sum(x * y)
    norm_x = tl.sqrt(tl.sum(x * x))
    norm_y = tl.sqrt(tl.sum(y * y))
    denom = norm_x * norm_y
    # torch.cosine_similarity uses x_norm * y_norm; guard zero-norm rows.
    out = tl.where(denom == 0.0, 0.0, dot_xy / denom)
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, similarity_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.similarity_dim = similarity_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        if x.dim() == 2:
            M, N = x.shape
        else:
            N = x.shape[-1]
            M = x.numel() // N
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_cosine_kernel[(M,)](
            x, y, out, M, N,
            self.clamp_min, self.clamp_max,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
