import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_embedding_kernel(
    x_ptr, weight_ptr, out_ptr,
    input_size, embedding_dim,
    BLOCK_INPUT: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    # argmax over input_size columns
    cols = tl.arange(0, BLOCK_INPUT)
    mask = cols < input_size
    vals = tl.load(x_ptr + row * input_size + cols, mask=mask, other=float('-inf'))
    idx = tl.argmax(vals, axis=0)
    # gather embedding row
    dims = tl.arange(0, BLOCK_DIM)
    dim_mask = dims < embedding_dim
    emb = tl.load(weight_ptr + idx * embedding_dim + dims, mask=dim_mask, other=0.0)
    tl.store(out_ptr + row * embedding_dim + dims, emb, mask=dim_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_size: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_size = input_size
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], self.embedding_dim), device=x.device, dtype=self.embedding.weight.dtype)
        grid = (x.shape[0],)
        _argmax_embedding_kernel[grid](
            x, self.embedding.weight, out,
            self.input_size, self.embedding_dim,
            BLOCK_INPUT=triton.next_power_of_2(self.input_size),
            BLOCK_DIM=triton.next_power_of_2(self.embedding_dim),
        )
        return out
