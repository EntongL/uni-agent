import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    num_rows,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row < num_rows:
        idx = tl.load(indices_ptr + row)
        cols = tl.arange(0, BLOCK_DIM)
        mask = cols < embedding_dim
        vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
        tl.store(out_ptr + row * embedding_dim + cols, tl.abs(vals), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer(
            "weight",
            torch.empty((num_embeddings, embedding_dim)).normal_(0.0, 1.0),
        )

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], self.embedding_dim),
            dtype=self.weight.dtype,
            device=x.device,
        )
        BLOCK_DIM = 128
        _embedding_abs_kernel[(x.shape[0],)](
            self.weight,
            x,
            out,
            self.embedding_dim,
            x.shape[0],
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
