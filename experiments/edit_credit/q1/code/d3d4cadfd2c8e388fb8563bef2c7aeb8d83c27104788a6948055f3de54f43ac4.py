import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(
    indices_ptr,
    weight_ptr,
    add_ptr,
    out_ptr,
    seq_len,
    emb_dim,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    s_mask = s_offs < seq_len
    d_mask = d_offs < emb_dim

    idx = tl.load(indices_ptr + s_offs, mask=s_mask, other=0)

    weight_ptrs = weight_ptr + idx[:, None] * emb_dim + d_offs[None, :]
    w = tl.load(weight_ptrs, mask=s_mask[:, None] & d_mask[None, :])
    add = tl.load(add_ptr + d_offs)
    out = w + add[None, :]
    out_ptrs = out_ptr + s_offs[:, None] * emb_dim + d_offs[None, :]
    tl.store(out_ptrs, out, mask=s_mask[:, None] & d_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        # Reference: F.embedding(indices, weight) -> 2D (seq_len, emb_dim)
        seq_len = indices.shape[-1]
        emb_dim = self.embedding.weight.shape[1]
        out = torch.empty((seq_len, emb_dim), device=x.device, dtype=self.embedding.weight.dtype)

        BLOCK_S = 32
        BLOCK_D = 64
        grid = (triton.cdiv(seq_len, BLOCK_S), triton.cdiv(emb_dim, BLOCK_D))
        _embedding_add_kernel[grid](
            indices,
            self.embedding.weight,
            self.add_value,
            out,
            seq_len,
            emb_dim,
            BLOCK_S=BLOCK_S,
            BLOCK_D=BLOCK_D,
        )
        return out
