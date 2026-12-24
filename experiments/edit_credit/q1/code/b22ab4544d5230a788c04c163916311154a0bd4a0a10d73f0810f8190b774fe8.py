import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(weight_ptr, idx_ptr, out_ptr,
                      embedding_dim,
                      BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    d_offsets = tl.arange(0, BLOCK_D)
    mask = d_offsets < embedding_dim
    base = weight_ptr + idx * embedding_dim
    vals = tl.load(base + d_offsets, mask=mask)
    out_base = out_ptr + row * embedding_dim
    tl.store(out_base + d_offsets, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding_dict = nn.ModuleDict({"embedding": nn.Embedding(num_embeddings, embedding_dim)})

    def forward(self, x):
        weight = self.embedding_dict["embedding"].weight
        rows = x.shape[0]
        out = torch.empty((rows, self.embedding_dim), device=x.device, dtype=weight.dtype)
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        _embedding_kernel[(rows,)](weight, x, out, self.embedding_dim, BLOCK_D=BLOCK_D)
        return out
