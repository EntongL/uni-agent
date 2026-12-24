import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(
    idx_ptr,
    weight_ptr,
    add_ptr,
    out_ptr,
    seq_len,
    D,
    BLOCK_D: tl.constexpr,
):
    # one program handles one (batch, seq) row
    r = tl.program_id(0)
    b = r // seq_len
    s = r % seq_len

    idx = tl.load(idx_ptr + b * seq_len + s)

    w_ptr_base = weight_ptr + idx * D
    out_ptr_base = out_ptr + r * D

    for d0 in tl.range(0, D, BLOCK_D):
        d = d0 + tl.arange(0, BLOCK_D)
        mask = d < D
        val = tl.load(w_ptr_base + d, mask=mask)
        add = tl.load(add_ptr + d, mask=mask)
        tl.store(out_ptr_base + d, val + add, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        B, S = indices.shape
        D = self.embedding.weight.shape[1]

        out = torch.empty((B, S, D), dtype=self.embedding.weight.dtype,
                          device=self.embedding.weight.device)

        BLOCK_D = 128
        grid = (B * S,)
        _embedding_add_kernel[grid](
            indices,
            self.embedding.weight,
            self.add_value,
            out,
            S,
            D,
            BLOCK_D=BLOCK_D,
        )
        return out
