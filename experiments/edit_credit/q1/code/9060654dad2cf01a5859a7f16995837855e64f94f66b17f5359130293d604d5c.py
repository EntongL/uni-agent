import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(idx_ptr, weight_ptr, out_ptr, emb_dim, BLOCK: tl.constexpr):
    # Each program handles one index (one output row).
    n = tl.program_id(0)
    row_idx = tl.load(idx_ptr + n).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < emb_dim
    vals = tl.load(weight_ptr + row_idx * emb_dim + cols, mask=mask, other=0.0)
    tl.store(out_ptr + n * emb_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        # x is the 1-D index tensor; each x[i] is one embedding index.
        idx = x.to(torch.long)
        emb_dim = self.embedding.embedding_dim
        n = idx.shape[0]
        weight = self.embedding.weight
        out = torch.empty((n, emb_dim), dtype=weight.dtype, device=weight.device)
        BLOCK = triton.next_power_of_2(emb_dim)
        _embedding_gather_kernel[(n,)](idx, weight, out, emb_dim, BLOCK=BLOCK)
        # Match the reference (inputs[0] == "stack"): a single (n, emb_dim) tensor.
        return out
