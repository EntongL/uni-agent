import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _min_kernel(
    input_ptr, out_ptr, max_norm,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    total = tl.num_programs(0) * BLOCK_SIZE
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    vals = tl.load(input_ptr + offs)
    result = tl.minimum(vals, max_norm)
    tl.store(out_ptr + offs, result)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.max_norm = max_norm
        self.embedding_dim = embedding_dim

    def forward(self, x):
        embedded = F.embedding(x, self.embedding.weight)
        out = torch.empty_like(embedded)
        total = embedded.numel()
        BLOCK_SIZE = 8
        grid = (total // BLOCK_SIZE,)
        _min_kernel[grid](embedded, out, self.max_norm, BLOCK_SIZE=BLOCK_SIZE)
        return out
