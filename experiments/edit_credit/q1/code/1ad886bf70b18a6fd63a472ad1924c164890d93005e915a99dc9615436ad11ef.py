import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    input_dim,
    embedding_dim,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    row = off // embedding_dim
    col = off % embedding_dim
    idx = tl.load(x_ptr + row, mask=mask, other=0).to(tl.int64)
    vals = tl.load(weight_ptr + idx * embedding_dim + col, mask=mask, other=0.0)
    result = vals + input_dim
    tl.store(out_ptr + off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_dim = input_dim

    def forward(self, x):
        weight = self.embedding.weight
        out = torch.zeros((x.shape[0], weight.shape[1]),
                          device=x.device, dtype=weight.dtype)
        embedding_dim = weight.shape[1]
        total = x.shape[0] * embedding_dim
        BLOCK = 1024
        grid = ((total + BLOCK - 1) // BLOCK,)
        _embedding_add_kernel[grid](
            x,
            weight,
            out,
            self.input_dim,
            embedding_dim,
            total,
            BLOCK=BLOCK,
        )
        return out
