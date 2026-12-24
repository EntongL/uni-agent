import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_pow_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    num_rows,
    EXponent: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(indices_ptr + row)
    dim = tl.arange(0, BLOCK_DIM)
    mask = dim < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + dim, mask=mask, other=0.0)
    if EXponent == 2:
        result = vals * vals
    elif EXponent == 1:
        result = vals
    else:
        result = tl.exp2(tl.log2(tl.abs(vals)) * EXponent) * tl.where(vals < 0, -1.0, 1.0)
    tl.store(out_ptr + row * embedding_dim + dim, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, exponent: float):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.exponent = exponent
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        out_shape = indices.shape + (self.embedding_dim,)
        out = torch.empty(out_shape, device=weight.device, dtype=weight.dtype)
        flat_indices = indices.reshape(-1)
        num_rows = flat_indices.numel()
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        _embedding_pow_kernel[(num_rows,)](
            weight,
            flat_indices,
            out,
            self.embedding_dim,
            num_rows,
            EXponent=int(self.exponent),
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
