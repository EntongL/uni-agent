import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(
    emb_ptr,
    x_ptr,
    out_ptr,
    num_elements,
    embedding_dim,
    is_stack,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < num_elements
    row = tl.load(x_ptr + idx, mask=mask, other=0)
    cols = tl.arange(0, BLOCK)
    dim_mask = cols < embedding_dim
    values = tl.load(emb_ptr + row[:, None] * embedding_dim + cols[None, :],
                     mask=mask[:, None] & dim_mask[None, :], other=0.0)
    if is_stack:
        out_idx = idx * embedding_dim + cols
    else:
        out_idx = (idx * embedding_dim + cols).to(tl.int64)
    tl.store(out_ptr + out_idx, values, mask=mask[:, None] & dim_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        x = x.reshape(-1)
        num_elements = x.numel()
        embedding_dim = self.embedding.embedding_dim
        is_stack = self.inputs == "stack"
        if is_stack:
            out = torch.empty((num_elements, embedding_dim),
                              dtype=self.embedding.weight.dtype,
                              device=self.embedding.weight.device)
        else:
            out = torch.empty((num_elements, embedding_dim),
                              dtype=self.embedding.weight.dtype,
                              device=self.embedding.weight.device)
        BLOCK = max(16, embedding_dim)
        grid = ((num_elements + BLOCK - 1) // BLOCK,)
        _embedding_kernel[grid](
            self.embedding.weight,
            x,
            out,
            num_elements,
            embedding_dim,
            is_stack,
            BLOCK=BLOCK,
        )
        return out
