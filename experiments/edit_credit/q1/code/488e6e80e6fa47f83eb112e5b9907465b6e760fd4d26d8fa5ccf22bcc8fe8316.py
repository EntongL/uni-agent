import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_gather_kernel(x_ptr, weight_ptr, out_ptr, num_elem, clamp_min, clamp_max,
                          embedding_dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elem
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    idx = tl.minimum(tl.maximum(xv, clamp_min), clamp_max).to(tl.int64)
    # gather embedding rows: weight[idx, :]
    dim_offs = tl.arange(0, BLOCK)
    # embedding_dim is small (50); use a second loop over dim in blocks of BLOCK
    for d0 in range(0, embedding_dim, BLOCK):
        d = d0 + dim_offs
        dmask = d < embedding_dim
        vals = tl.load(weight_ptr + idx * embedding_dim + d, mask=mask & dmask, other=0.0)
        tl.store(out_ptr + offs * embedding_dim + d, vals, mask=mask & dmask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer("weight", torch.randn(num_embeddings, embedding_dim))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape + (self.embedding_dim,), device=x.device, dtype=self.weight.dtype)
        num_elem = x.numel()
        BLOCK = 64
        grid = (triton.cdiv(num_elem, BLOCK),)
        _clamp_gather_kernel[grid](
            x, self.weight, out, num_elem, self.clamp_min, self.clamp_max,
            self.embedding_dim, BLOCK=BLOCK,
        )
        return out
