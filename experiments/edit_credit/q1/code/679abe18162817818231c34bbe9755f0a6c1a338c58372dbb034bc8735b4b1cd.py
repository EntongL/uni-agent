import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_sigmoid_kernel(
    indices_ptr,
    weight_ptr,
    out_ptr,
    embedding_dim,
    seq_length,
    BLOCK_DIM: tl.constexpr,
    BLOCK_SEQ: tl.constexpr,
):
    pid = tl.program_id(0)
    seq_start = pid * BLOCK_SEQ
    seq_offsets = seq_start + tl.arange(0, BLOCK_SEQ)
    seq_mask = seq_offsets < seq_length
    indices = tl.load(indices_ptr + seq_offsets, mask=seq_mask, other=0)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offsets < embedding_dim
    # gather rows: [BLOCK_SEQ, BLOCK_DIM]
    row_ptrs = weight_ptr + indices[:, None] * embedding_dim + dim_offsets[None, :]
    mask = seq_mask[:, None] & dim_mask[None, :]
    vals = tl.load(row_ptrs, mask=mask, other=0.0)
    result = tl.sigmoid(vals)
    out_ptrs = out_ptr + seq_offsets[:, None] * embedding_dim + dim_offsets[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.weight = torch.randn(vocab_size, embedding_dim) * 0.02

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_length = x.shape[0]
        out = torch.empty((seq_length, self.embedding_dim),
                          dtype=self.weight.dtype, device=self.weight.device)
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        BLOCK_SEQ = 16
        grid = (triton.cdiv(seq_length, BLOCK_SEQ),)
        _embedding_sigmoid_kernel[grid](
            x, self.weight, out,
            self.embedding_dim, seq_length,
            BLOCK_DIM=BLOCK_DIM, BLOCK_SEQ=BLOCK_SEQ,
        )
        return out
