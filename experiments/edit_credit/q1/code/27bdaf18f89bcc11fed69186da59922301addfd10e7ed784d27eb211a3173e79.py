import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_count_nonzero_kernel(
    weight_ptr, indices_ptr, out_ptr,
    embedding_dim,
    BLK: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    base = weight_ptr + idx * embedding_dim
    offs = tl.arange(0, BLK)
    vals = tl.load(base + offs)
    cnt = tl.sum((vals != 0).to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + row, cnt)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, indices, count_nonzero_axis):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.indices = indices
        self.count_nonzero_axis = count_nonzero_axis
        self._embedding_dim = embedding_dim

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
        BLK = triton.next_power_of_2(self._embedding_dim)
        _embed_count_nonzero_kernel[(x.shape[0],)](
            self.embedding.weight, x, out, self._embedding_dim, BLK=BLK
        )
        return out
