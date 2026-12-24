import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_gather_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    clamp_min,
    clamp_max,
    dim,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    # Fixed grid of 256 programs; loop tiles with program stride.
    for base in range(pid * BLOCK, N, npg * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N

        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        xc = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
        # torch.Tensor.long() truncates toward zero (not round-to-even).
        # Implement truncation portably without tl.math/tl.where:
        #   floor(x)      for x >= 0
        #   ceil(x)       for x <  0   (== floor(x + 1) here)
        # For the clamped range [-0.5, 0.5] every index is 0.
        pos = tl.maximum(xc, 0.0).to(tl.int64)
        neg = tl.maximum(-xc, 0.0).to(tl.int64)
        idx = pos - neg

        # Each input element produces one dim-vector.
        # out[idx * dim + col] = W[idx, col]  -> flattened output of numel * dim.
        cols = offs % dim
        val = tl.load(w_ptr + idx * dim + cols, mask=mask, other=0.0)
        tl.store(out_ptr + offs * dim + cols, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        dim = self.embedding.embedding_dim
        w = self.embedding.weight  # (num_embeddings, dim)

        out = torch.empty(N * dim, dtype=x.dtype, device=x.device)

        BLOCK = 128
        grid = (256,)
        _clamp_gather_kernel[grid](
            x,
            w,
            out,
            self.clamp_min,
            self.clamp_max,
            dim,
            N,
            BLOCK=BLOCK,
        )
        return out
