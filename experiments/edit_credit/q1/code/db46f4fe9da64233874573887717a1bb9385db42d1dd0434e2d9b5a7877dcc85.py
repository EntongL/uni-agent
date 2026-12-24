import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(embed_ptr, idx_ptr, out_ptr,
                           embedding_dim,
                           BLOCK_E: tl.constexpr):
    pid_m = tl.program_id(0)
    idx = tl.load(idx_ptr + pid_m)
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < embedding_dim
    # Load the embedding row for this index
    row_ptr = embed_ptr + idx * embedding_dim + offs_e
    vals = tl.load(row_ptr, mask=mask_e)
    # Apply tanh
    res = tl.math.tanh(vals)
    # Store to output
    out_ptr_off = pid_m * embedding_dim + offs_e
    tl.store(out_ptr + out_ptr_off, res, mask=mask_e)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        emb_weight = self.embedding.weight
        x_shape = x.shape
        x_flat = x.reshape(-1)
        num_tokens = x_flat.shape[0]
        out = torch.empty((num_tokens, self.embedding_dim), device=x.device, dtype=emb_weight.dtype)
        BLOCK_E = triton.next_power_of_2(self.embedding_dim)
        _embedding_tanh_kernel[(num_tokens,)](
            emb_weight, x_flat, out,
            self.embedding_dim,
            BLOCK_E=BLOCK_E,
        )
        return out.reshape(*x_shape[:-1], self.embedding_dim) if len(x_shape) > 1 else out
