import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    weight_ptr, indices_ptr, out_ptr,
    num_tokens, embedding_dim,
    BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
):
    # out is laid out as [num_tokens, embedding_dim] (flat over all elements)
    pid = tl.program_id(0)
    token_start = pid * BLOCK_T
    if token_start >= num_tokens:
        return
    token_off = token_start + tl.arange(0, BLOCK_T)
    token_mask = token_off < num_tokens
    idx = tl.load(indices_ptr + token_off, mask=token_mask, other=0)
    dim_off = tl.arange(0, BLOCK_D)
    dim_mask = dim_off < embedding_dim
    vals = tl.load(weight_ptr + idx[:, None] * embedding_dim + dim_off[None, :],
                   mask=token_mask[:, None] & dim_mask[None, :], other=0.0)
    tl.store(out_ptr + token_off[:, None] * embedding_dim + dim_off[None, :],
             vals, mask=token_mask[:, None] & dim_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        # x is a list of 1-D index tensors
        indices = torch.cat([xi.reshape(-1) for xi in x])
        num_tokens = indices.numel()
        embedding_dim = self.embedding.embedding_dim
        out = torch.empty((num_tokens, embedding_dim),
                          device=indices.device, dtype=self.embedding.weight.dtype)
        BLOCK_T = 16
        BLOCK_D = max(16, triton.next_power_of_2(embedding_dim))
        grid = ((num_tokens + BLOCK_T - 1) // BLOCK_T,)
        _embedding_gather_kernel[grid](
            self.embedding.weight, indices, out,
            num_tokens, embedding_dim,
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
        )
        if self.inputs == "stack":
            # each embedding(xi) has shape [len(xi), embedding_dim];
            # stack over dim=0 -> [len(x), len(xi), embedding_dim]
            sizes = [xi.numel() for xi in x]
            return out.reshape(len(x), sizes[0], embedding_dim)
        # cat over dim=0 -> [num_tokens, embedding_dim]
        return out
