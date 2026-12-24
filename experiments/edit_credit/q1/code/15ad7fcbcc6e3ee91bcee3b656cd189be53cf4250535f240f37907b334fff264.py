import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_add_kernel(idx_ptr, emb_ptr, add_ptr, out_ptr, D,
                      BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    e = tl.load(emb_ptr + idx * D + offs, mask=mask)
    a = tl.load(add_ptr + offs, mask=mask)
    tl.store(out_ptr + row * D + offs, e + a, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        weight = self.embedding.weight
        D = weight.shape[1]
        flat_idx = indices.reshape(-1).contiguous()
        out = torch.empty(flat_idx.shape, dtype=weight.dtype,
                          device=weight.device)
        BLOCK_D = 1
        while BLOCK_D < D:
            BLOCK_D *= 2
        _embed_add_kernel[(flat_idx.numel(),)](
            flat_idx, weight, self.add_value, out, D, BLOCK_D=BLOCK_D)
        return out.reshape(indices.shape + (D,))


if __name__ == "__main__":
    pass
