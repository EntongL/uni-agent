import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cast_kernel(X, Out, clamp_min, clamp_max, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    cmin = tl.full((), clamp_min, dtype=tl.float32)
    cmax = tl.full((), clamp_max, dtype=tl.float32)
    xc = tl.minimum(tl.maximum(x, cmin), cmax)
    idx = xc.to(tl.int64)
    tl.store(Out + offs, idx, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        idx = torch.empty(x.shape, dtype=torch.long, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _clamp_cast_kernel[grid](x, idx, self.clamp_min, self.clamp_max, n, BLOCK_SIZE=BLOCK_SIZE)
        return self.embedding(idx)
