import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(
    embed_ptr,      # *f32 embedding weight table [vocab_size, dim]
    indices_ptr,    # index tensor (seq_len,)
    out_ptr,        # *f32 output [seq_len, dim]
    dim,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim
    idx = tl.load(indices_ptr + row)
    val = tl.load(embed_ptr + idx * dim + offs, mask=mask)
    val = tl.math.tanh(val)
    tl.store(out_ptr + row * dim + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        w = self.embedding.weight
        dim = self.embedding_dim
        seq_len = x.shape[0]
        out = torch.empty((seq_len, dim), dtype=w.dtype, device=w.device)
        BLOCK_SIZE = triton.next_power_of_2(dim)
        _embedding_tanh_kernel[(seq_len,)](
            w, x, out, dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
