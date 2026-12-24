import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(
    emb_ptr,
    idx_ptr,
    out_ptr,
    embedding_dim,
    seq_len,
    EMBEDDING_DIM: tl.constexpr,
):
    # Each program handles one sequence position (row).
    pos = tl.program_id(0)
    if pos < seq_len:
        idx = tl.load(idx_ptr + pos)
        cols = tl.arange(0, EMBEDDING_DIM)
        vals = tl.load(emb_ptr + idx * embedding_dim + cols)
        tl.store(out_ptr + pos * embedding_dim + cols, vals)


@triton.jit
def _embedding_cat_kernel(
    emb_ptr,
    idx_ptr,
    out_ptr,
    embedding_dim,
    seq_len,
    EMBEDDING_DIM: tl.constexpr,
):
    # For cat, each xi is a scalar index -> one row of embedding_dim.
    # Result shape is (seq_len, embedding_dim), same layout as stack here.
    pos = tl.program_id(0)
    if pos < seq_len:
        idx = tl.load(idx_ptr + pos)
        cols = tl.arange(0, EMBEDDING_DIM)
        vals = tl.load(emb_ptr + idx * embedding_dim + cols)
        tl.store(out_ptr + pos * embedding_dim + cols, vals)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        idx = x.reshape(-1)
        seq_len = idx.numel()
        embedding_dim = self.embedding_dim
        weight = self.embedding.weight

        if self.inputs == "stack":
            out = torch.empty((seq_len, embedding_dim), dtype=weight.dtype, device=weight.device)
            _embedding_stack_kernel[(seq_len,)](
                weight, idx, out, embedding_dim, seq_len,
                EMBEDDING_DIM=embedding_dim,
            )
        else:
            out = torch.empty((seq_len, embedding_dim), dtype=weight.dtype, device=weight.device)
            _embedding_cat_kernel[(seq_len,)](
                weight, idx, out, embedding_dim, seq_len,
                EMBEDDING_DIM=embedding_dim,
            )
        return out
