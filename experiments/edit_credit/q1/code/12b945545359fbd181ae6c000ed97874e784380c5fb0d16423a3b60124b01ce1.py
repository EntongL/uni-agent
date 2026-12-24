import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(embed_ptr, indices_ptr, out_ptr,
                       num_embeddings, embedding_dim, seq_len,
                       IS_STACK: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    d = tl.arange(0, BLOCK_D)
    mask = d < embedding_dim
    vals = tl.load(embed_ptr + idx * embedding_dim + d, mask=mask, other=0.0)
    if IS_STACK:
        out_row = row
    else:
        out_row = row
    tl.store(out_ptr + out_row * embedding_dim + d, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        x = x.contiguous()
        seq_len = x.shape[0]
        embedding_dim = self.embedding.embedding_dim
        out = torch.empty((seq_len, embedding_dim),
                          device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_D = 16
        grid = (seq_len,)
        _embedding_kernel[grid](
            self.embedding.weight, x, out,
            self.embedding.num_embeddings, embedding_dim, seq_len,
            IS_STACK=True, BLOCK_D=BLOCK_D,
        )
        return out
