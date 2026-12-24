import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clip_kernel(
    weight_ptr,       # [num_embeddings, embedding_dim]
    idx_ptr,          # [seq_len]
    out_ptr,          # [seq_len, embedding_dim]
    seq_len,
    num_embeddings,
    embedding_dim,
    max_norm,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    if row < seq_len:
        idx = tl.load(idx_ptr + row)
        d = tl.arange(0, BLOCK_D)
        mask = d < embedding_dim
        vals = tl.load(weight_ptr + idx * embedding_dim + d, mask=mask)
        vals = tl.minimum(vals, max_norm)
        tl.store(out_ptr + row * embedding_dim + d, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = max_norm

    def forward(self, x):
        weight = self.embedding.weight
        x_flat = x.reshape(-1)
        seq_len = x_flat.shape[0]
        out = torch.empty(
            (seq_len, self.embedding_dim),
            device=weight.device,
            dtype=weight.dtype,
        )
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        _embedding_clip_kernel[(seq_len,)](
            weight,
            x_flat,
            out,
            seq_len,
            self.num_embeddings,
            self.embedding_dim,
            self.max_norm,
            BLOCK_D=BLOCK_D,
        )
        return out
