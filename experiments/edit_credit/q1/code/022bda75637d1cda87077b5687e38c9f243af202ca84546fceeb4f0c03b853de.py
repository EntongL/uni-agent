import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    weight_ptr,          # float32 [num_embeddings, embedding_dim]
    idx_ptr,             # int64 [num_tokens]
    out_ptr,             # float32 [num_tokens, embedding_dim]
    num_tokens,
    max_norm,
    EMBEDDING_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    # Gather the full embedding row for this token (embedding_dim <= 16).
    idx = tl.load(idx_ptr + pid)
    d = tl.arange(0, EMBEDDING_DIM)
    mask = d < EMBEDDING_DIM
    w = tl.load(weight_ptr + idx * EMBEDDING_DIM + d, mask=mask)
    # clip(x, max=max_norm) => min(x, max_norm)
    w = tl.minimum(w, max_norm)
    tl.store(out_ptr + pid * EMBEDDING_DIM + d, w, mask=mask)


@triton.jit
def _tile_loop_kernel(
    out_ptr,             # float32 [num_tokens, embedding_dim]
    max_norm,
    num_tokens,
    EMBEDDING_DIM: tl.constexpr,
):
    # Fixed-grid elementwise tile loop over every output element.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = num_tokens * EMBEDDING_DIM
    off = pid
    step = npg
    while off < total:
        e = tl.load(out_ptr + off)
        e = tl.minimum(e, max_norm)
        tl.store(out_ptr + off, e)
        off += step


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.max_norm = max_norm
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        dev = weight.device
        num_tokens = x.shape[0]
        D = self.embedding_dim

        out = torch.empty((num_tokens, D), dtype=weight.dtype, device=dev)
        idx = x.reshape(-1).to(torch.int64).contiguous()

        if num_tokens > 0:
            _embedding_gather_kernel[(num_tokens,)](
                weight, idx, out, num_tokens, self.max_norm,
                EMBEDDING_DIM=D,
            )
            # Fixed grid of 256 programs looping tiles over the whole tensor.
            _tile_loop_kernel[(256,)](out, self.max_norm, num_tokens, EMBEDDING_DIM=D)

        return out
