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
    vals = tl.load(weight_ptr + row_idx * emb_dim + cols)
    tl.store(out_ptr + n * emb_dim + cols, vals)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        # x is the list produced by get_inputs; x[0] is the 1-D index tensor.
        idx = x[0].reshape(-1).to(torch.long)
        emb_dim = self.embedding.embedding_dim
        n = idx.shape[0]
        weight = self.embedding.weight
        out = torch.empty((n, emb_dim), dtype=weight.dtype, device=weight.device)
        BLOCK = max(16, triton.next_power_of_2(emb_dim))
        _embedding_gather_kernel[(n,)](idx, weight, out, emb_dim, BLOCK=BLOCK)
        # Match the reference structure: list of per-index embedding tensors.
        return [out[i] for i in range(n)]
