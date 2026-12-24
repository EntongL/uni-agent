import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(IDX, W, Y, T, E,
                          BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
    # W: (num_embeddings, E) row-major; IDX: (T,) int64; Y: (T, E)
    t0 = tl.program_id(0) * BLOCK_T
    d0 = tl.program_id(1) * BLOCK_D

    t_offs = t0 + tl.arange(0, BLOCK_T)
    d_offs = d0 + tl.arange(0, BLOCK_D)
    t_mask = t_offs < T

    idx = tl.load(IDX + t_offs, mask=t_mask, other=0)

    ptrs = W + idx[:, None] * E + d_offs[None, :]
    x = tl.load(ptrs, mask=t_mask[:, None], other=0.0)
    x = tl.abs(x)
    tl.store(Y + t_offs[:, None] * E + d_offs[None, :], x, mask=t_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        )

    def forward(self, x):
        T = x.shape[0]
        E = self.embedding_dim
        out = torch.empty((T, E), dtype=self.weight.dtype, device=x.device)
        if T == 0:
            return out
        BLOCK_T = 16
        BLOCK_D = 64
        grid = (triton.cdiv(T, BLOCK_T), triton.cdiv(E, BLOCK_D))
        _embedding_abs_kernel[grid](x, self.weight, out, T, E,
                                    BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D)
        return out
