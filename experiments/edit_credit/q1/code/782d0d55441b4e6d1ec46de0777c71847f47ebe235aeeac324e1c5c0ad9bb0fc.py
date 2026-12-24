import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, weight_ptr, out_ptr,
    clamp_min, clamp_max,
    embedding_dim, numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one row of x (one index)
    row = pid
    if row >= numel:
        return
    x_val = tl.load(x_ptr + row)
    x_val = tl.maximum(tl.minimum(x_val, clamp_max), clamp_min)
    idx = x_val.to(tl.int64)
    # Load the embedding row for idx and write to output
    cols = tl.arange(0, BLOCK)
    mask = cols < embedding_dim
    vec = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * embedding_dim + cols, vec, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.nn.Parameter(torch.randn(num_embeddings, embedding_dim))

    def forward(self, x):
        x = x.reshape(-1)
        numel = x.numel()
        out = torch.empty((numel, self.embedding_dim), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(self.embedding_dim)
        _clamp_embedding_kernel[(numel,)](
            x, self.weight, out,
            self.clamp_min, self.clamp_max,
            self.embedding_dim, numel,
            BLOCK=BLOCK,
        )
        return out
