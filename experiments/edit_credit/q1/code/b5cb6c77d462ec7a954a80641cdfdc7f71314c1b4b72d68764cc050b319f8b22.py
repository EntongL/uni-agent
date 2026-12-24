import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    weight_ptr,
    index_ptr,
    out_ptr,
    embedding_dim,
    is_stack,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.load(index_ptr + pid).to(tl.int32)
    cols = tl.arange(0, BLOCK)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0)
    # stack: out [N, 1, D] -> offset pid * D + cols
    # cat:   out [N, D]   -> offset pid * D + cols
    tl.store(out_ptr + pid * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.inputs = inputs
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        # x is a list of 1-element tensors: [tensor([1]), tensor([2]), ...]
        # Build a flat index tensor on the same device as the weight
        indices = torch.cat([xi.reshape(-1) for xi in x])
        n = indices.shape[0]
        D = self.embedding_dim
        weight = self.embedding.weight
        is_stack = self.inputs == "stack"
        if is_stack:
            out = torch.empty((n, 1, D), dtype=weight.dtype, device=weight.device)
        else:
            out = torch.empty((n, D), dtype=weight.dtype, device=weight.device)
        BLOCK = triton.next_power_of_2(D)
        _embedding_gather_kernel[(n,)](
            weight,
            indices,
            out,
            D,
            is_stack,
            BLOCK=BLOCK,
        )
        return out
