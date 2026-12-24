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
    # Use expm1 approximation: for small |x|, use Taylor series to avoid catastrophic cancellation
    abs_vals = tl.abs(vals)
    small = abs_vals < 0.5
    # Taylor: x + x^2/2 + x^3/6 + x^4/24 + x^5/120
    x2 = vals * vals
    taylor = vals + x2 * (0.5 + vals * (1.0/6.0 + vals * (1.0/24.0 + vals * (1.0/120.0))))
    exp_result = tl.exp(vals) - 1
    result = tl.where(small, taylor, exp_result)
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
