import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_relu_kernel(embedding_ptr, indices_ptr, out_ptr,
                            embedding_dim, seq_len,
                            BLOCK_DIM: tl.constexpr, BLOCK_SEQ: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one sequence position
    seq_idx = pid
    if seq_idx < seq_len:
        idx = tl.load(indices_ptr + seq_idx)
        dim_offsets = tl.arange(0, BLOCK_DIM)
        mask = dim_offsets < embedding_dim
        vals = tl.load(embedding_ptr + idx * embedding_dim + dim_offsets,
                       mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)
        tl.store(out_ptr + seq_idx * embedding_dim + dim_offsets, vals,
                 mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_num, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(embedding_num, embedding_dim)
        self._embedding_dim = embedding_dim

    def forward(self, x):
        out = torch.empty((x.shape[0], self._embedding_dim),
                          device=x.device,
                          dtype=self.embedding.weight.dtype)
        seq_len = x.shape[0]
        BLOCK_DIM = triton.next_power_of_2(self._embedding_dim)
        _embedding_relu_kernel[(seq_len,)](
            self.embedding.weight, x, out,
            self._embedding_dim, seq_len,
            BLOCK_DIM=BLOCK_DIM, BLOCK_SEQ=1,
        )
        return out
