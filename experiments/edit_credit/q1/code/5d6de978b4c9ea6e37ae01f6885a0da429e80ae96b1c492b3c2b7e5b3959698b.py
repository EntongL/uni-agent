import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,
    idx_ptr,
    out_ptr,
    embedding_dim,
    seq_len,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < embedding_dim

    idx = tl.load(idx_ptr + row)

    # row offset in the embedding weight table
    base = idx.to(tl.int64) * embedding_dim

    # gather the embedding row for this token
    vals = tl.load(weight_ptr + base + cols, mask=mask, other=0.0)
    vals = tl.abs(vals)

    tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty((num_embeddings, embedding_dim), dtype=torch.float32)
        )

    def forward(self, x):
        x = x.reshape(-1)
        seq_len = x.numel()
        embedding_dim = self.embedding_dim

        out = torch.empty(
            (seq_len, embedding_dim), dtype=self.weight.dtype, device=self.weight.device
        )

        BLOCK_D = _next_pow2(embedding_dim)
        grid = (seq_len,)
        _embedding_abs_kernel[grid](
            self.weight,
            x,
            out,
            embedding_dim,
            seq_len,
            BLOCK_D=BLOCK_D,
        )
        return out
