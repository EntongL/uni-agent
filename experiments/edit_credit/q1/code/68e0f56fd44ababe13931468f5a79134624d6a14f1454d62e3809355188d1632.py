import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_mean_kernel(emb_ptr, tgt_ptr, out_ptr, N, inv_n, BLOCK_SIZE: tl.constexpr):
    # Single program; loop over the (B*D) flattened element tiles via num_programs(0).
    nprog = tl.num_programs(0)
    total = 0.0
    for start in range(0, N, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        e = tl.load(emb_ptr + offs, mask=mask, other=0.0)
        t = tl.load(tgt_ptr + offs, mask=mask, other=0.0)
        diff = e - t
        total += tl.sum(tl.where(mask, diff * diff, 0.0))
    tl.store(out_ptr, total * inv_n)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)

    def forward(self, x, target):
        embedded = self.embedding(x)
        N = embedded.numel()
        out = torch.empty(1, device=x.device, dtype=target.dtype)
        _mse_mean_kernel[(1,)](
            embedded, target, out, N, 1.0 / N, BLOCK_SIZE=128,
        )
        return out
