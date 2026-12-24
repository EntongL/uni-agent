import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cast_gather_kernel(x_ptr, w_ptr, out_ptr, N, dim, num_embeddings,
                              clamp_min, clamp_max,
                              BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_E: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    n_mask = n_offs < N
    d_mask = d_offs < dim

    # clamp -> cast to long (integer index)
    x = tl.load(x_ptr + n_offs, mask=n_mask, other=0.0)
    x = tl.maximum(tl.minimum(x, clamp_max), clamp_min)
    idx = x.to(tl.int64)

    # gather row idx for all dims via a single 2D load + one-hot sum
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < num_embeddings
    w = tl.load(w_ptr + e_offs[:, None] * dim + d_offs[None, :],
                mask=e_mask[:, None] & d_mask[None, :], other=0.0)          # (E, D)
    onehot = (e_offs[:, None, None] == idx[None, :, None])                  # (E, N, 1)
    sel = w[None, :, :] * onehot                                            # (E, N, D)
    row = tl.sum(sel, axis=0)                                               # (N, D)

    tl.store(out_ptr + n_offs[:, None] * dim + d_offs[None, :],
             row, mask=n_mask[:, None] & d_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1)
        N = x2d.numel()
        out = torch.empty((N, self.embedding_dim), device=x.device, dtype=x.dtype)
        BLOCK_N = 32
        BLOCK_D = 16
        BLOCK_E = 16
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(self.embedding_dim, BLOCK_D))
        _clamp_cast_gather_kernel[grid](
            x2d, self.embedding.weight, out, N, self.embedding_dim, self.num_embeddings,
            self.clamp_min, self.clamp_max,
            BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, BLOCK_E=BLOCK_E,
        )
        return out.reshape(orig_shape + (self.embedding_dim,))
