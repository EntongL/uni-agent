import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_rsqrt_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    # Each program handles one row of the (flattened) input index tensor.
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    cols = tl.arange(0, BLOCK_DIM)
    vec = tl.load(weight_ptr + idx * embedding_dim + cols)
    norm = tl.rsqrt(tl.sum(vec * vec) + 1e-9)
    tl.store(out_ptr + row * embedding_dim + cols, vec * norm)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.register_buffer(
            "weight", torch.randn(num_embeddings, embedding_dim) * 0.02
        )

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(
            (n, self.embedding_dim),
            device=x.device,
            dtype=self.weight.dtype,
        )
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        _embedding_rsqrt_kernel[(n,)](
            self.weight,
            x,
            out,
            self.embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out.reshape(x.shape + (self.embedding_dim,))
