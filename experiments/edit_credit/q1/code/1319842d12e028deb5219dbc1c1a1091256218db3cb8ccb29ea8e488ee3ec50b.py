import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(weight_ptr, indices_ptr, add_value_ptr, out_ptr,
                          embedding_dim, batch_size, seq_len,
                          BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (batch, seq) element
    b = pid // seq_len
    s = pid % seq_len
    idx = tl.load(indices_ptr + b * seq_len + s)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    emb = tl.load(weight_ptr + idx * embedding_dim + dim_offsets, mask=mask)
    add_val = tl.load(add_value_ptr + dim_offsets, mask=mask)
    result = emb + add_val
    tl.store(out_ptr + (b * seq_len + s) * embedding_dim + dim_offsets,
             result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        out = torch.empty((indices.shape[0], indices.shape[1],
                           self.embedding.weight.shape[1]),
                          device=indices.device,
                          dtype=self.embedding.weight.dtype)
        batch_size = indices.shape[0]
        seq_len = indices.shape[1]
        embedding_dim = self.embedding.weight.shape[1]
        _embedding_add_kernel[(batch_size * seq_len,)](
            self.embedding.weight, indices, self.add_value, out,
            embedding_dim, batch_size, seq_len,
            BLOCK_DIM=512,
        )
        return out
