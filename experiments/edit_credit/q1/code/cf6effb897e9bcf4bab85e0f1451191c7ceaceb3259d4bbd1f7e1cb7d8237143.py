import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    num_rows,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    base = weight_ptr + idx.to(tl.int64) * embedding_dim
    vals = tl.load(base + offs, mask=mask)
    vals = tl.abs(vals)
    tl.store(out_ptr + row * embedding_dim + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        out = torch.empty(
            (x.numel(), weight.shape[1]),
            device=weight.device,
            dtype=weight.dtype,
        )
        num_rows = x.numel()
        if num_rows > 0:
            BLOCK_SIZE = triton.next_power_of_2(weight.shape[1])
            _embedding_abs_kernel[(num_rows,)](
                weight,
                x.reshape(-1),
                out,
                weight.shape[1],
                num_rows,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return out
