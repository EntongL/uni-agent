import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(emb_ptr, idx_ptr, out_ptr,
                           embedding_dim,
                           BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    d_offsets = tl.arange(0, BLOCK_D)
    d_mask = d_offsets < embedding_dim

    idx = tl.load(idx_ptr + pid_m)
    emb_row = emb_ptr + idx * embedding_dim + d_offsets
    vals = tl.load(emb_row, mask=d_mask, other=0.0)
    result = tl.math.tanh(vals)
    out_offsets = pid_m * embedding_dim + d_offsets
    tl.store(out_ptr + out_offsets, result, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x_flat = x.reshape(-1)
        num_tokens = x_flat.numel()
        emb_dim = self.embedding_dim
        BLOCK_D = triton.next_power_of_2(emb_dim)
        out = torch.empty((num_tokens, emb_dim), device=x.device, dtype=self.embedding.weight.dtype)
        _embedding_tanh_kernel[(num_tokens,)](
            self.embedding.weight, x_flat, out,
            emb_dim,
            BLOCK_D=BLOCK_D,
        )
        return out
