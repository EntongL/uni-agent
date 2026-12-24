import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_gather_kernel(
    X, E, OUT,
    clamp_min, clamp_max,
    N, D,
    BLOCK: tl.constexpr,
    D_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    x = tl.load(X + offs, mask=mask, other=0.0)
    xc = tl.clamp(x, clamp_min, clamp_max)
    idx = xc.to(tl.int32)

    d = tl.arange(0, D_BLOCK)
    dmask = d < D
    ptrs = E + idx[:, None] * D + d[None, :]
    m2 = mask[:, None] & dmask[None, :]
    val = tl.load(ptrs, mask=m2, other=0.0)
    tl.store(OUT + offs[:, None] * D + d[None, :], val, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        dev = x.device
        x2d = x.reshape(-1)
        N = x2d.numel()
        D = self.embedding_dim

        w = self.embedding.weight.to(dev)
        out = torch.empty((N, D), dtype=w.dtype, device=dev)

        BLOCK = 64
        D_BLOCK = triton.next_power_of_2(D)
        grid = (triton.cdiv(N, BLOCK),)
        _clamp_gather_kernel[grid](
            x2d, w, out,
            self.clamp_min, self.clamp_max,
            N, D,
            BLOCK=BLOCK,
            D_BLOCK=D_BLOCK,
        )
        return out.reshape(*x.shape, D)
