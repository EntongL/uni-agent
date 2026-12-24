import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(emb_ptr, idx_ptr, out_ptr, dim,
                             BLOCK_DIM: tl.constexpr):
    i = tl.program_id(0)
    d = tl.program_id(1)
    idx = tl.load(idx_ptr + i)
    dim_off = d * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    mask = dim_off < dim
    val = tl.load(emb_ptr + idx * dim + dim_off, mask=mask, other=0.0)
    tl.store(out_ptr + i * dim + dim_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.inputs = inputs
        self.register_buffer(
            "emb_weight",
            torch.empty((num_embeddings, embedding_dim), dtype=torch.float32))

    def forward(self, x):
        idx = x.to(torch.int32).contiguous()
        n_idx = idx.shape[0]
        dim = self.embedding_dim
        out = torch.empty((n_idx, dim), dtype=self.emb_weight.dtype,
                          device=self.emb_weight.device)
        block_dim = max(16, triton.next_power_of_2(dim))
        grid = (n_idx, (dim + block_dim - 1) // block_dim)
        _embedding_gather_kernel[grid](
            self.emb_weight, idx, out, dim,
            BLOCK_DIM=block_dim)
        return out
