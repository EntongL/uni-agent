import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(IDX, W, Y, T, E,
                          BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
    # Fused embedding lookup + abs.
    #   IDX: (T,) int64 token ids
    #   W:   (num_embeddings, E) embedding weight table (row-major)
    #   Y:   (T, E) output, written in-place-safe (separate buffer)
    # Each program handles a (BLOCK_T, BLOCK_D) tile of the output: it gathers
    # the requested embedding rows by index, applies abs, and stores.
    t0 = tl.program_id(0) * BLOCK_T
    d0 = tl.program_id(1) * BLOCK_D

    t_offs = t0 + tl.arange(0, BLOCK_T)
    d_offs = d0 + tl.arange(0, BLOCK_D)
    t_mask = t_offs < T

    idx = tl.load(IDX + t_offs, mask=t_mask, other=0)

    # gather embedding rows: W[idx, :]
    ptrs = W + idx[:, None] * E + d_offs[None, :]
    x = tl.load(ptrs, mask=t_mask[:, None], other=0.0)

    # apply abs in fp32 and store
    y = tl.abs(x.to(tl.float32))
    tl.store(Y + t_offs[:, None] * E + d_offs[None, :], y, mask=t_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        T = x.shape[0]
        E = self.embedding_dim
        weight = self.embedding.weight
        out = torch.empty((T, E), dtype=weight.dtype, device=x.device)
        if T == 0:
            return out
        BLOCK_T = 16
        BLOCK_D = 64
        grid = (triton.cdiv(T, BLOCK_T), triton.cdiv(E, BLOCK_D))
        _embedding_abs_kernel[grid](x, weight, out, T, E,
                                    BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D)
        return out
