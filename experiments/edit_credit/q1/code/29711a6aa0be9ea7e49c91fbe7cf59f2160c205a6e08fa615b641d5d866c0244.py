import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    n_tokens,
    num_embeddings,
    EMBEDDING_DIM: tl.constexpr,
):
    # Each program handles one token (row). The embedding weight is a
    # contiguous [num_embeddings, EMBEDDING_DIM] tensor; row i starts at
    # weight_ptr + i * EMBEDDING_DIM.
    pid = tl.program_id(0)
    if pid >= n_tokens:
        return

    idx = tl.load(indices_ptr + pid)
    idx = tl.minimum(idx, num_embeddings - 1)

    cols = tl.arange(0, EMBEDDING_DIM)
    src = weight_ptr + idx * EMBEDDING_DIM + cols
    vals = tl.load(src)
    vals = tl.abs(vals)
    dst = out_ptr + pid * EMBEDDING_DIM + cols
    tl.store(dst, vals)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        indices = x.reshape(-1)
        n_tokens = indices.numel()
        out = torch.empty(
            (n_tokens, self.embedding_dim),
            dtype=weight.dtype,
            device=weight.device,
        )
        grid = (n_tokens,)
        _embedding_abs_kernel[grid](
            weight,
            indices,
            out,
            n_tokens,
            self.num_embeddings,
            EMBEDDING_DIM=self.embedding_dim,
        )
        return out.view(x.shape[0], self.embedding_dim)
