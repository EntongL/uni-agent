import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_gather_kernel(x_ptr, weight_ptr, out_ptr, num_elem, clamp_min, clamp_max,
                          embedding_dim, BLOCK: tl.constexpr, BLOCK_D: tl.constexpr):
    num_blocks = tl.cdiv(num_elem, BLOCK)
    for b in range(0, num_blocks):
        offs = b * BLOCK + tl.arange(0, BLOCK)
        mask = offs < num_elem
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
        idx = tl.minimum(tl.maximum(xv, clamp_min), clamp_max).to(tl.int32)
        d = tl.arange(0, BLOCK_D)
        dmask = d < embedding_dim
        wbase = idx * embedding_dim
        vals = tl.load(weight_ptr + wbase + d, mask=mask & dmask, other=0.0)
        tl.store(out_ptr + offs * embedding_dim + d, vals, mask=mask & dmask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.contiguous()
        weight = self.embedding.weight.contiguous()
        out = torch.empty(x.shape + (self.embedding_dim,),
                          device=x.device, dtype=weight.dtype)
        num_elem = x.numel()
        BLOCK = 32
        BLOCK_D = 64
        _clamp_gather_kernel[(1,)](
            x, weight, out, num_elem, self.clamp_min, self.clamp_max,
            self.embedding_dim, BLOCK=BLOCK, BLOCK_D=BLOCK_D,
        )
        return out
