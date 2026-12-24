import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embed_kernel(X, W, OUT, embedding_dim,
                        cmin, cmax, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    d_mask = d < embedding_dim

    x = tl.load(X + row * embedding_dim + d, mask=d_mask, other=0.0)
    idx = tl.minimum(tl.maximum(x, cmin), cmax).to(tl.int64)

    w = tl.load(W + idx[None, :] * embedding_dim + d[:, None],
                mask=d_mask[None, :], other=0.0)
    tl.store(OUT + row * embedding_dim + d[:, None], w, mask=d_mask[None, :])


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
        BLOCK = triton.next_power_of_2(D)
        _clamp_embed_kernel[(n_elem,)](
            x, self.weight, out, D, self.clamp_min, self.clamp_max, BLOCK=BLOCK
        )
        return out.view(x.shape + (D,))
