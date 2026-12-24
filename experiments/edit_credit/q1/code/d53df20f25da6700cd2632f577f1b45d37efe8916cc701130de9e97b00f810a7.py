import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cast_kernel(X, OUT, n_elem, cmin, cmax, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask)
    y = tl.minimum(tl.maximum(x, cmin), cmax)
    y = y.to(tl.int64)
    tl.store(OUT + offs, y, mask=mask)


@triton.jit
def _embed_kernel(IDX, W, OUT, embedding_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    mask = d < embedding_dim
    idx = tl.load(IDX + row)
    val = tl.load(W + idx * embedding_dim + d, mask=mask)
    tl.store(OUT + row * embedding_dim + d, val, mask=mask)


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
        idx = torch.empty(x.shape, dtype=torch.long, device=x.device)
        BLOCK_SIZE = 256
        _clamp_cast_kernel[(triton.cdiv(n_elem, BLOCK_SIZE),)](
            x, idx, n_elem, self.clamp_min, self.clamp_max, BLOCK_SIZE=BLOCK_SIZE
        )

        rows = idx.numel()
        D = self.embedding_dim
        BLOCK = triton.next_power_of_2(D)
        out = torch.empty((rows, D), dtype=x.dtype, device=x.device)
        _embed_kernel[(rows,)](idx, self.weight, out, D, BLOCK=BLOCK)
        return out.view(x.shape + (D,))
