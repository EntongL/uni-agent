import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_all_kernel(
    x_ptr, weight_ptr, out_ptr,
    batch_size,
    EMBEDDING_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(x_ptr + row)  # embedding index for this row
    d = tl.arange(0, EMBEDDING_DIM)
    vals = tl.load(weight_ptr + idx * EMBEDDING_DIM + d)
    nz = (vals != 0).to(tl.int32)
    all_true = tl.min(nz)  # 1 iff every element is nonzero
    tl.store(out_ptr + row, all_true.to(tl.int1))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.embed = F.embedding
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self._embedding_dim = embedding_dim

    def forward(self, x):
        x = x.reshape(-1).contiguous()
        batch_size = x.numel()
        embedding_dim = self._embedding_dim
        out = torch.empty((batch_size,), dtype=torch.bool, device=x.device)
        _embed_all_kernel[(batch_size,)](
            x, self.weight, out,
            batch_size,
            EMBEDDING_DIM=embedding_dim,
        )
        return out
