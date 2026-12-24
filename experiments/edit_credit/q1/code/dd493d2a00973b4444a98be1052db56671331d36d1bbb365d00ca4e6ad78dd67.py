import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(embed_ptr, idx_ptr, out_ptr,
                           embedding_dim,
                           BLOCK_E: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_e = tl.program_id(1)

    idx = tl.load(idx_ptr + pid_m)

    e_offsets = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offsets < embedding_dim

    # Load embedding row: embed_ptr[idx * embedding_dim + e_offsets]
    vals = tl.load(embed_ptr + idx * embedding_dim + e_offsets, mask=e_mask)

    # Apply tanh
    vals = tl.math.tanh(vals)

    # Store to output: out_ptr[pid_m * embedding_dim + e_offsets]
    tl.store(out_ptr + pid_m * embedding_dim + e_offsets, vals, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.to(torch.long)
        num_tokens = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty((num_tokens, embedding_dim), device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_E = triton.next_power_of_2(embedding_dim)
        grid = (num_tokens, triton.cdiv(embedding_dim, BLOCK_E))
        _embedding_tanh_kernel[grid](
            self.embedding.weight, x, out,
            embedding_dim,
            BLOCK_E=BLOCK_E,
        )
        return out
