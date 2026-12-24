import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(emb_ptr, idx_ptr, out_ptr,
                           embedding_dim,
                           BLOCK_DIM: tl.constexpr):
    pid_m = tl.program_id(0)
    # Load the index for this row
    idx = tl.load(idx_ptr + pid_m)
    # Compute source and destination pointers
    src_ptr = emb_ptr + idx * embedding_dim
    dst_ptr = out_ptr + pid_m * embedding_dim
    # Load embedding row and apply tanh
    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < embedding_dim
    vals = tl.load(src_ptr + offs, mask=mask)
    result = tl.math.tanh(vals)
    tl.store(dst_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        num_rows = x_flat.shape[0]
        emb_dim = self.embedding_dim
        # Next power of 2 for BLOCK_DIM
        BLOCK_DIM = triton.next_power_of_2(emb_dim)
        out = torch.empty((num_rows, emb_dim), dtype=self.embedding.weight.dtype, device=x.device)
        _embedding_tanh_kernel[(num_rows,)](
            self.embedding.weight, x_flat, out,
            emb_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out.reshape(*x_shape[:-1], emb_dim) if len(x_shape) > 1 else out
