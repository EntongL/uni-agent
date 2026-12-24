import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(
    idx_ptr,        # pointer to int64 token indices (batch*seq)
    w_ptr,          # pointer to float32 embedding weight (num_embeddings, embedding_dim)
    out_ptr,        # pointer to float32 output (batch*seq, embedding_dim)
    embedding_dim,
    total_elems,    # batch * seq
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    # token index for this row
    token = tl.load(idx_ptr + row).to(tl.int32)
    # embedding row base in weight matrix
    w_base = w_ptr + token * embedding_dim

    offs = tl.arange(0, BLOCK_SIZE)
    # mask for tail if embedding_dim not multiple of BLOCK_SIZE
    mask = offs < embedding_dim

    vals = tl.load(w_base + offs, mask=mask)

    # compute tanh manually: tanh(x) = (e^x - e^-x) / (e^x + e^-x)
    # equivalently: 1 - 2 / (exp(2x) + 1)
    exp_2x = tl.exp(2.0 * vals)
    vals = 1.0 - 2.0 / (exp_2x + 1.0)

    out_base = out_ptr + row * embedding_dim
    tl.store(out_base + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        total = batch_size * seq_len
        embedding_dim = self.embedding_dim

        # flatten indices to contiguous int64
        idx_flat = x.reshape(-1).to(torch.int64)

        out = torch.empty((total, embedding_dim), device=x.device, dtype=torch.float32)
        weight = self.embedding.weight

        # one program per row (total = batch*seq, small: 128*5=640)
        BLOCK_SIZE = triton.next_power_of_2(embedding_dim)
        grid = (total,)
        _embedding_tanh_kernel[grid](
            idx_flat, weight, out,
            embedding_dim, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(batch_size, seq_len, embedding_dim)
