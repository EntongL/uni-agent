import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_clamp_kernel(X, Y, Out,
                         M, N,
                         BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N

    x_ptr = X + row * N + offs_n
    y_ptr = Y + row * N + offs_n

    mask_full = (N % BLOCK_N == 0)
    if mask_full:
        x = tl.load(x_ptr)
        y = tl.load(y_ptr)
    else:
        x = tl.load(x_ptr, mask=mask, other=0.0)
        y = tl.load(y_ptr, mask=mask, other=0.0)

    xf = x.to(tl.float32)
    yf = y.to(tl.float32)

    dot = tl.sum(xf * yf, axis=0)
    nx = tl.sqrt(tl.sum(xf * xf, axis=0))
    ny = tl.sqrt(tl.sum(yf * yf, axis=0))

    denom = nx * ny
    # avoid div by zero
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    sim = tl.clamp(sim, 0.0, 1.0)

    out_ptr = Out + row
    tl.store(out_ptr, sim)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), device=x.device, dtype=torch.float32)

        BLOCK_N = triton.next_power_of_2(N)
        _cosine_clamp_kernel[(M,)](x, y, out, M, N, BLOCK_N=BLOCK_N)
        return out


embedding_dim = 128


def get_inputs():
    x = torch.randn(64, embedding_dim)
    y = torch.randn(64, embedding_dim)
    return [x, y]


def get_init_inputs():
    return [embedding_dim]
