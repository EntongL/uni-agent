import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, weights_ptr, out_ptr,
    clamp_min, clamp_max, embedding_dim, numel, num_embeddings,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    chunk = (numel + nprog - 1) // nprog
    start = pid * chunk
    end = tl.minimum(start + chunk, numel)
    for i in range(start, end, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < end
        x = tl.load(x_ptr + offs, mask=mask, other=0)
        xc = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
        idx = xc.to(tl.int64)
        idx = tl.minimum(tl.maximum(idx, 0), num_embeddings - 1)
        for e in range(0, embedding_dim):
            w = tl.load(weights_ptr + idx * embedding_dim + e, mask=mask, other=0)
            tl.store(out_ptr + offs * embedding_dim + e, w, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        out_shape = tuple(x.shape) + (self.embedding_dim,)
        out = torch.zeros(out_shape, dtype=self.embedding.weight.dtype, device=x.device)
        numel = x.numel()
        grid = (64,)
        _clamp_embedding_kernel[grid](
            x, self.embedding.weight, out,
            self.clamp_min, self.clamp_max, self.embedding_dim, numel, self.num_embeddings,
            BLOCK=128,
        )
        return out
