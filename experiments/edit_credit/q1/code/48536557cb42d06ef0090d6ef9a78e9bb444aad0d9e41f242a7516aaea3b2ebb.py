import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(embed_ptr, idx_ptr, out_ptr,
                           embedding_dim,
                           BLOCK_E: tl.constexpr):
    pid_m = tl.program_id(0)
    # Load the index for this row, cast to int32 for pointer arithmetic
    idx = tl.load(idx_ptr + pid_m).to(tl.int32)
    # Compute column offsets
    col_offsets = tl.arange(0, BLOCK_E)
    # Mask to avoid OOB reads when BLOCK_E > embedding_dim
    mask = col_offsets < embedding_dim
    # Load embedding row: embed_ptr[idx * embedding_dim + col]
    embed_vals = tl.load(embed_ptr + idx * embedding_dim + col_offsets, mask=mask)
    # Apply tanh using exp: tanh(x) = (exp(2x)-1)/(exp(2x)+1)
    two_x = 2.0 * embed_vals
    exp_two_x = tl.exp(two_x)
    result = (exp_two_x - 1.0) / (exp_two_x + 1.0)
    # Store to output
    tl.store(out_ptr + pid_m * embedding_dim + col_offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        num_rows = x_flat.shape[0]
        embed_weight = self.embedding.weight  # (vocab_size, embedding_dim)
        out = torch.empty((num_rows, self.embedding_dim), device=x.device, dtype=embed_weight.dtype)
        BLOCK_E = triton.next_power_of_2(self.embedding_dim)
        _embedding_tanh_kernel[(num_rows,)](
            embed_weight, x_flat, out,
            self.embedding_dim,
            BLOCK_E=BLOCK_E,
        )
        if len(x_shape) == 1:
            return out
        return out.view(*x_shape, self.embedding_dim)
