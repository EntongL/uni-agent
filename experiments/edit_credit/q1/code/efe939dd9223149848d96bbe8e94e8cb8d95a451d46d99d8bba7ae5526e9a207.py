import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_expm1_kernel(
    weight_ptr, indices_ptr, out_ptr,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    cols = tl.arange(0, BLOCK_DIM)
    vals = tl.load(weight_ptr + idx * embedding_dim + cols)
    # expm1(x) = x * (1 + x/2 + x^2/6 + x^3/24 + x^4/120 + x^5/720)
    # This form avoids catastrophic cancellation for small x
    x = vals
    poly = 1.0 + x * (0.5 + x * (1.0/6.0 + x * (1.0/24.0 + x * (1.0/120.0 + x * (1.0/720.0)))))
    small_result = x * poly
    large_result = tl.exp(x) - 1.0
    result = tl.where(tl.abs(x) < 0.5, small_result, large_result)
    tl.store(out_ptr + row * embedding_dim + cols, result)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self._embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], self._embedding_dim, device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_DIM = triton.next_power_of_2(self._embedding_dim)
        _embedding_expm1_kernel[(x.shape[0],)](self.embedding.weight, x, out, self._embedding_dim, BLOCK_DIM=BLOCK_DIM)
        return out
