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
    N,
    dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask)
    xc = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    idx = xc.to(tl.int64)

    rows = offs // dim
    cols = offs - rows * dim

    # gather weight[idx, col]
    w_off = idx * dim + cols
    val = tl.load(w_ptr + w_off, mask=mask)

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = x.numel()
        dim = self.embedding.embedding_dim
        w = self.embedding.weight  # (num_embeddings, dim)

        out = torch.empty(shape, dtype=x.dtype, device=x.device)

        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _clamp_gather_kernel[grid](
            x,
            w,
            out,
            self.clamp_min,
            self.clamp_max,
            N,
            dim,
            BLOCK=BLOCK,
        )
        return out
