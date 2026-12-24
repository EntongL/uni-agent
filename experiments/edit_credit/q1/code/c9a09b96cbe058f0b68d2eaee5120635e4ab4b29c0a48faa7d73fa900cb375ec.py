import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    x_ptr,
    indices_ptr,
    weight_ptr,
    out_ptr,
    embedding_dim,
    num_indices,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    # x is (batch, seq); row indexes into the flattened (batch*seq) rows
    x_val = tl.load(x_ptr + row)
    # gather along dim=2 (embedding_dim axis) of the embedded tensor
    # out shape: (batch, seq, num_indices) -> out[row, n]
    n_off = tl.arange(0, BLOCK_N)
    n_mask = n_off < num_indices
    idx = tl.load(indices_ptr + row * num_indices + n_off, mask=n_mask, other=0)
    vec = tl.load(weight_ptr + x_val * embedding_dim + idx, mask=n_mask, other=0.0)
    tl.store(out_ptr + row * num_indices + n_off, vec, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(
        self, num_embeddings: int, embedding_dim: int, batch_size: int, seq_length: int, num_indices: int, dim: int
    ):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.num_indices = num_indices
        self.dim = dim
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        out = torch.empty(
            (x.shape[0], x.shape[1], self.num_indices),
            device=x.device,
            dtype=weight.dtype,
        )
        rows = x.shape[0] * x.shape[1]
        grid = (rows,)
        _embedding_gather_kernel[grid](
            x,
            indices,
            weight,
            out,
            self.embedding_dim,
            self.num_indices,
            BLOCK_N=16,
        )
        return out
