import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    X,            # *fp32, input [M]
    W,            # *fp32, embedding weight [num_embeddings, embedding_dim]
    OUT,          # *fp32, output [M, embedding_dim]
    clamp_min,
    clamp_max,
    num_embeddings,
    embedding_dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, embedding_dim)

    x = tl.load(X + offs_m)
    xc = tl.clamp(x, clamp_min, clamp_max)
    idx = xc.to(tl.int64)

    w_ptrs = W + idx[:, None] * embedding_dim + offs_d[None, :]
    vals = tl.load(w_ptrs)
    tl.store(OUT + offs_m[:, None] * embedding_dim + offs_d[None, :], vals)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        shape = x.shape
        x2d = x.reshape(-1, self.embedding_dim)
        M = x2d.shape[0]

        out = torch.empty((M, self.embedding_dim), dtype=weight.dtype,
                          device=x.device)
        BLOCK = 128
        grid = (triton.cdiv(M, BLOCK),)
        _clamp_embedding_kernel[grid](
            x2d, weight, out,
            self.clamp_min, self.clamp_max,
            self.num_embeddings, self.embedding_dim,
            BLOCK=BLOCK,
        )
        return out.reshape(shape[:-1] + (self.embedding_dim,))


clamp_min = -0.5
clamp_max = 0.5
num_embeddings = 10
embedding_dim = 50


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [clamp_min, clamp_max, num_embeddings, embedding_dim]
