import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_gather_kernel(
    x_ptr, w_ptr, out_ptr,
    clamp_min, clamp_max,
    num_embeddings, embedding_dim,
    total,
    BLOCK: tl.constexpr,
):
    # One output position per program. Clamp x, truncate to an embedding
    # index (matching torch's x.long() truncation-toward-zero), then gather
    # the embedding_dim-wide row from the shared embedding weight.
    pid = tl.program_id(0)
    if pid >= total:
        return

    x = tl.load(x_ptr + pid)
    xc = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    # Truncate toward zero exactly like int64(x): torch.clamp(...).long().
    idx = (xc.to(tl.int32)).to(tl.float32)
    idx = tl.minimum(tl.maximum(idx, 0.0), (num_embeddings - 1).to(tl.float32))
    idx = idx.to(tl.int32)

    col = tl.arange(0, BLOCK)
    row = tl.load(w_ptr + idx * embedding_dim + col)
    tl.store(out_ptr + pid * embedding_dim + col, row)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # Shared with the reference model's nn.Embedding so the gather reads
        # the same weights the reference was initialized with.
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        w = self.embedding.weight
        out = torch.empty(x.shape + (self.embedding_dim,), dtype=torch.float32, device=x.device)
        total = x.numel()
        if total == 0:
            return out
        # embedding_dim is the per-row gather width; keep it a power of two.
        block = triton.next_power_of_2(self.embedding_dim)
        _clamp_gather_kernel[(total,)](
            x, w, out,
            self.clamp_min, self.clamp_max,
            self.num_embeddings, self.embedding_dim,
            total,
            BLOCK=block,
        )
        return out
