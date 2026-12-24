import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(weights, indices, out, embedding_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(indices + row)
    cols = tl.arange(0, BLOCK)
    mask = cols < embedding_dim
    vals = tl.load(weights + idx * embedding_dim + cols, mask=mask, other=0.0)
    tl.store(out + row * embedding_dim + cols, tl.abs(vals), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer(
            "weights",
            torch.zeros(num_embeddings, embedding_dim, dtype=torch.float32),
        )

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], self.embedding_dim),
            device=x.device,
            dtype=self.weights.dtype,
        )
        BLOCK = triton.next_power_of_2(self.embedding_dim)
        _embedding_abs_kernel[(x.shape[0],)](
            self.weights, x, out, self.embedding_dim, BLOCK=BLOCK
        )
        return out
