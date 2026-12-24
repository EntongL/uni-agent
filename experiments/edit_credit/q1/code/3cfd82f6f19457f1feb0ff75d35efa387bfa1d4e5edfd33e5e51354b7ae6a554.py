import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    weight_ptr, indices_ptr, out_ptr,
    embedding_dim, num_indices,
    BLOCK_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # Each program handles one index (row) of the gathered output.
    row = tl.program_id(0)
    if row < num_indices:
        idx = tl.load(indices_ptr + row)
        dim_offsets = tl.arange(0, BLOCK_DIM)
        mask = dim_offsets < embedding_dim
        values = tl.load(weight_ptr + idx * embedding_dim + dim_offsets, mask=mask, other=0)
        tl.store(out_ptr + row * embedding_dim + dim_offsets, values, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        # x is a list of 1-D index tensors
        indices = torch.cat(x) if isinstance(x, (list, tuple)) else x
        num_indices = indices.numel()
        is_stack = (self.inputs == "stack")

        if is_stack:
            # stack along dim 0: each input tensor becomes a separate row-group
            # Result shape: (len(x), N_i, embedding_dim) where N_i is len of each input
            # Simpler: produce flat gathered (total, embedding_dim) then reshape
            out = torch.empty((num_indices, self.embedding_dim), dtype=weight.dtype, device=weight.device)
        else:
            out = torch.empty((num_indices, self.embedding_dim), dtype=weight.dtype, device=weight.device)

        grid = (num_indices,)
        _embedding_gather_kernel[grid](
            weight, indices, out,
            self.embedding_dim, num_indices,
            BLOCK_DIM=triton.next_power_of_2(self.embedding_dim),
            BLOCK_N=1,
        )

        if is_stack:
            # stack: split back into per-input lengths and stack
            lens = [xi.numel() for xi in x]
            parts = []
            start = 0
            for n in lens:
                parts.append(out[start:start + n].reshape(n, self.embedding_dim))
                start += n
            return torch.stack(parts, dim=0)
        else:
            return out
