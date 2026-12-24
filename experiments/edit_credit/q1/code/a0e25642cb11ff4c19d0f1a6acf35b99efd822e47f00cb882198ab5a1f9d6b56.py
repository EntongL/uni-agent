import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(emb_ptr, idx_ptr, addv_ptr, out_ptr,
                    total, embedding_dim, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    base = row * embedding_dim
    offs_d = tl.arange(0, BLOCK_D)
    mask = offs_d < embedding_dim
    idx = tl.load(idx_ptr + row)
    e = tl.load(emb_ptr + idx * embedding_dim + offs_d, mask=mask)
    a = tl.load(addv_ptr + offs_d, mask=mask)
    tl.store(out_ptr + base + offs_d, e + a, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        weight = self.embedding.weight
        idx = indices.reshape(-1)
        n = idx.numel()
        dim = self.embedding_dim
        out = torch.empty((n, dim), dtype=weight.dtype, device=weight.device)
        BLOCK_D = max(16, triton.next_power_of_2(dim))
        _emb_add_kernel[(n,)](
            weight, idx, self.add_value, out, n, dim, BLOCK_D=BLOCK_D
        )
        return out.view_as(indices).view(indices.shape[0], indices.shape[1], dim)
