import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embed_kernel(X, W, OUT, n_elem, embedding_dim,
                        cmin, cmax, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    d = tl.program_id(1)
    d_offs = d * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    d_mask = d_offs < embedding_dim

    idx = tl.minimum(tl.maximum(tl.load(X + row), cmin), cmax).to(tl.int64)

    w = tl.load(W + idx * embedding_dim + d_offs, mask=d_mask)
    tl.store(OUT + row * embedding_dim + d_offs, w, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        )
        nn.init.normal_(self.weight)

    def forward(self, x):
        n_elem = x.numel()
        D = self.embedding_dim
        out = torch.empty((n_elem, D), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 64
        _clamp_embed_kernel[(n_elem, triton.cdiv(D, BLOCK_SIZE))](
            x, self.weight, out, n_elem, D,
            self.clamp_min, self.clamp_max, BLOCK_SIZE=BLOCK_SIZE
        )
        return out.view(x.shape + (D,))
