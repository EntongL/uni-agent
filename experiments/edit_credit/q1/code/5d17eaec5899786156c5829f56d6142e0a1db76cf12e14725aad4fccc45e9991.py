import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,        # *fp32, shape [num_embeddings, embedding_dim]
    ids_ptr,           # *int64, shape [N]
    out_ptr,           # *fp32, shape [N, embedding_dim]
    embedding_dim,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    mask = offs_e < embedding_dim

    idx = tl.load(ids_ptr + pid)
    row_ptr = weight_ptr + idx * embedding_dim

    vals = tl.load(row_ptr + offs_e, mask=mask)
    vals = tl.abs(vals)

    tl.store(out_ptr + pid * embedding_dim + offs_e, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        x = x.reshape(-1)
        N = x.shape[0]
        out = torch.empty((N, self.embedding_dim),
                          device=weight.device, dtype=weight.dtype)
        BLOCK_E = triton.next_power_of_2(self.embedding_dim)
        _embedding_abs_kernel[(N,)](
            weight, x, out,
            self.embedding_dim,
            BLOCK_E=BLOCK_E,
        )
        return out
